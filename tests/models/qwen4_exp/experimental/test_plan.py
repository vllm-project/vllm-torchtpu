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
"""The experimental model plan: profiles, variants, kernel options, no switches."""

import importlib
import pathlib
import re
import sys
import types
from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
)
from vllm_torchtpu.models.qwen4_exp.experimental.variants import (
    DEFAULTS,
    VARIANTS,
    Variant,
)

E = pathlib.Path(plan.__file__).parent
POINTS = ("c1", "c4", "c8", "c16", "c32", "c48")


def _config(profile=None, **additional):
    if profile is not None:
        additional["model_plan"] = {"profile": profile}
    return NS(additional_config=additional)


@pytest.fixture
def unbound():
    plan.unbind()
    yield
    plan.unbind()


def test_every_profile_pins_every_slot_with_known_variants():
    assert DEFAULT_PROFILE == "agentx-c32"
    assert set(PROFILES) == {f"agentx-{p}" for p in POINTS}
    for name, slots in PROFILES.items():
        assert set(slots) == set(VARIANTS), name
        for slot, choices in slots.items():
            assert choices and set(choices) <= set(VARIANTS[slot]), (name, slot)


def test_variants_set_only_known_features():
    for slot, variants in VARIANTS.items():
        for name, variant in variants.items():
            assert set(variant.features) <= set(DEFAULTS), (slot, name)


@pytest.mark.parametrize("module", sorted(plan.KERNEL_OPTIONS))
def test_every_kernel_option_module_imports_and_takes_its_features(module, unbound):
    mod = importlib.import_module(module, plan.__package__)
    plan.unbind()
    keys = plan.KERNEL_OPTIONS[module]
    assert set(keys.values()) <= set(DEFAULTS), module
    # Each module's own default is the feature's default (unbound behavior).
    assert {k: mod._OPTIONS[k] for k in keys} == {
        k: DEFAULTS[f] for k, f in keys.items()
    }, module
    mod.configure(**{k: DEFAULTS[f] for k, f in keys.items()})


def test_profile_selection(unbound):
    for point in POINTS:
        got = plan.resolve_plan(_config(f"agentx-{point}"))
        assert got == {"agentx_point": point}
    assert plan.resolve_plan(_config()) == {"agentx_point": "c32"}
    with pytest.raises(ValueError):
        plan.resolve_plan(_config("nope"))
    with pytest.raises(ValueError):
        plan.profile_name(NS(additional_config={"model_plan": {"x": 1}}))


def test_plans_match_snapshot(unbound):
    import json

    snap = json.loads((E / "validation" / "plan_snapshot.json").read_text())
    got = {name: plan.resolve_plan(_config(name)) for name in PROFILES}
    assert got == snap["plans"], "update validation/plan_snapshot.json with the PR"
    assert snap["default"] == DEFAULT_PROFILE


def test_unbound_features_are_the_defaults(unbound):
    assert plan.bound_plan() is None
    assert plan.features() == {**DEFAULTS, "PLE_CPU_OFFLOAD": False}
    assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
    with pytest.raises(KeyError):
        plan.value("NO_SUCH_FEATURE")


def test_bind_sets_value_and_kernel_options(monkeypatch, unbound):
    calls = []
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: calls.append(kw))
    assert plan.bind(_config("agentx-c16")) == {"agentx_point": "c16"}
    assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
    assert plan.value("VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK") == 1024
    plan.bind(_config("agentx-c32"))
    assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 2
    assert calls == [{}, {}]
    from vllm_torchtpu import model_features

    # Features that only turn on a graph-neutral shared field stay out.
    neutral = {
        plan.SHARED_FEATURES[field]
        for field in model_features.graph_neutral_fields()
        if field in plan.SHARED_FEATURES
    }
    assert plan.compile_key_factors() == {
        "model_plan": {"agentx_point": "c32"},
        "model_plan_features": {
            name: v for name, v in plan.features().items() if name not in neutral
        },
    }


def test_override_is_scoped(monkeypatch, unbound):
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: None)
    with plan.override(VLLM_TPU_QSA_MAIN_KV_DCP=2):
        assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 2
    assert plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") == 0
    with pytest.raises(KeyError), plan.override(NO_SUCH_FEATURE=1):
        pass


def test_ple_cpu_offload_follows_the_engram_config(monkeypatch, unbound):
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: None)
    cfg = _config("agentx-c48")
    plan.bind(cfg)
    assert plan.value("PLE_CPU_OFFLOAD") is False
    cfg.additional_config["qwen4_exp"] = {"engram_config": {"cpu_offload": True}}
    plan.bind(cfg)
    assert plan.value("PLE_CPU_OFFLOAD") is True


def test_compile_key_tells_profiles_apart(monkeypatch, unbound):
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: None)
    keys = []
    for point in POINTS:
        plan.bind(_config(f"agentx-{point}"))
        keys.append(repr(plan.compile_key_factors()))
    assert len(set(keys)) == len(POINTS)


def test_config_overrides_read_only_the_engram_offload():
    assert plan.config_overrides(_config()) == {"PLE_CPU_OFFLOAD": False}
    assert plan.config_overrides(NS(additional_config=None)) == {
        "PLE_CPU_OFFLOAD": False
    }
    assert plan.config_overrides(_config(qwen4_exp="x")) == {"PLE_CPU_OFFLOAD": False}
    on = _config(qwen4_exp={"engram_config": {"cpu_offload": 1}})
    assert plan.config_overrides(on) == {"PLE_CPU_OFFLOAD": True}


def test_profile_name_default_and_errors():
    assert plan.profile_name(_config()) == DEFAULT_PROFILE
    assert plan.profile_name(NS(additional_config=None)) == DEFAULT_PROFILE
    assert plan.profile_name(_config(model_plan={})) == DEFAULT_PROFILE
    for name in PROFILES:
        assert plan.profile_name(_config(name)) == name
    with pytest.raises(ValueError, match="must look like"):
        plan.profile_name(_config(model_plan="agentx-c32"))
    with pytest.raises(ValueError, match="Unknown Qwen3.8-Flash profile"):
        plan.profile_name(_config("agentx-c2"))


def test_resolve_plan_raises_without_an_eligible_variant(monkeypatch):
    never = Variant({}, eligible=lambda cfg: False)
    monkeypatch.setitem(VARIANTS, "fake_slot", {"never": never})
    monkeypatch.setitem(
        PROFILES, "fake", {**PROFILES[DEFAULT_PROFILE], "fake_slot": ("never",)}
    )
    with pytest.raises(ValueError, match="no eligible fake_slot variant"):
        plan.resolve_plan(_config("fake"))


def test_shared_features_need_no_bind(unbound):
    assert set(plan.SHARED_FEATURES.values()) <= set(DEFAULTS)
    assert not set(plan.SHARED_FEATURES) & set(plan.ALWAYS_SHARED_FEATURES)
    for name in PROFILES:
        cfg = _config(name)
        feats = plan.features(plan.resolve_plan(cfg), cfg)
        got = plan.shared_features(cfg)
        assert got == {
            **{s: feats[f] for s, f in plan.SHARED_FEATURES.items()},
            **plan.ALWAYS_SHARED_FEATURES,
        }
        assert plan.bound_plan() is None
    with pytest.raises(ValueError):
        plan.shared_features(_config("nope"))


def test_compile_key_factors_unbound(unbound):
    from vllm_torchtpu import model_features

    # Features that only turn on a graph-neutral shared field stay out.
    neutral = {
        plan.SHARED_FEATURES[field]
        for field in model_features.graph_neutral_fields()
        if field in plan.SHARED_FEATURES
    }
    features = {**DEFAULTS, "PLE_CPU_OFFLOAD": False}
    assert plan.compile_key_factors() == {
        "model_plan": None,
        "model_plan_features": {
            name: v for name, v in features.items() if name not in neutral
        },
    }


def test_graph_neutral_shared_features_stay_out_of_the_compile_key(
    monkeypatch, unbound
):
    import dataclasses
    import hashlib
    import json

    from vllm_torchtpu import model_features
    from vllm_torchtpu.compilation import tpu_compiler

    @dataclasses.dataclass(frozen=True)
    class Features(model_features.SharedFeatures):
        segment_tokenize: bool = dataclasses.field(
            default=False, metadata=model_features.GRAPH_NEUTRAL
        )
        paw_skip_full: bool = False

    monkeypatch.setattr(model_features, "SharedFeatures", Features)
    # The fields' entries come with the PRs that add them (#3992, #4003).
    monkeypatch.setattr(
        plan,
        "SHARED_FEATURES",
        {
            "segment_tokenize": "VLLM_TPU_SEGMENT_TOKENIZE",
            "paw_skip_full": "VLLM_TPU_PAW_SKIP_FULL",
        },
    )
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: None)
    # The factor `compute_tpu_compilation_hash` hashes once the runner
    # registers `compile_key_factors` as this model's env_factors.
    monkeypatch.setattr(
        tpu_compiler, "_MODEL_ENV_FACTORS", {"qwen4_exp": plan.compile_key_factors}
    )

    def key():
        factors = tpu_compiler._model_env_factors(None)
        return hashlib.sha256(json.dumps(factors, sort_keys=True).encode()).digest()

    default = key()
    neutral = plan.SHARED_FEATURES["segment_tokenize"]
    graph = plan.SHARED_FEATURES["paw_skip_full"]
    assert neutral not in plan.compile_key_factors()["model_plan_features"]
    with plan.override(**{neutral: not plan.value(neutral)}):
        assert key() == default
    with plan.override(**{graph: not plan.value(graph)}):
        assert key() != default


def test_shared_feature_plan_values_only_feed_shared_features():
    # `compile_key_factors` may leave a graph-neutral field's plan feature out
    # only because no model code reads it: it only turns on the shared field.
    shared = plan.SHARED_FEATURES.values()
    names = re.compile(r"\b(?:" + "|".join(map(re.escape, shared)) + r")\b")
    readers = [
        path.relative_to(E).as_posix()
        for path in sorted(E.rglob("*.py"))
        if shared
        and path.name not in ("plan.py", "variants.py", "profiles.py")
        and names.search(path.read_text())
    ]
    assert not readers
    # plan.py itself pushes KERNEL_OPTIONS features into kernel, op and
    # megakernel modules (`configure_kernels`), so none may be a shared one.
    kernel_features = {
        f for keys in plan.KERNEL_OPTIONS.values() for f in keys.values()
    }
    assert set(plan.SHARED_FEATURES.values()).isdisjoint(kernel_features)


def test_configure_kernels_hands_each_module_its_features(monkeypatch, unbound):
    received = {}
    module = types.ModuleType("fake_kernel")
    module.configure = lambda **options: received.update(options)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, f"{plan.__package__}.fake_kernel", module)
    monkeypatch.setattr(
        plan,
        "KERNEL_OPTIONS",
        {".fake_kernel": {"DCP": "VLLM_TPU_QSA_MAIN_KV_DCP"}},
    )
    plan.bind(_config("agentx-c32"))
    assert received == {"DCP": 2}
    plan.unbind()
    assert received == {"DCP": 0}


# Reads that stay: the served recipe's --additional-config keys (no
# environment, no shared env module).
_ALLOWED = {
    "__init__.py": "serves(): the model_plan key that opts a config in",
    "plan.py": "the model_plan profile and qwen4_exp.engram_config",
    "config.py": "tpu_cpu_pinning / KV budget pin additional_config defaults",
    "model.py": "qwen4_exp HC prefill tiles in additional_config (served recipe)",
    "mtp.py": "qwen4_exp HC prefill tiles in additional_config (served recipe)",
    "attention.py": "qwen4_exp qsa_prefill_bound_stab in additional_config",
    "megakernel/runtime/__init__.py": "additional_config megakernel options",
    "megakernel/runtime/driver.py": "additional_config megakernel options",
    "megakernel/runtime/qwen38_driver.py": "writes vllm.envs attributes (noaot)",
    "megakernel/models/qwen35_candidate30.py": "docstring (megakernel profile key)",
    "megakernel/runtime/qwen38_gdn_state.py": "docstring (import note)",
}
_SWITCH = re.compile(
    r"os\.environ|os\.getenv|\bgetenv\(|vllm_torchtpu import envs\b"
    r"|vllm_torchtpu\.envs\b|vllm\.envs|additional_config"
)


def test_experimental_reads_no_global_switches():
    offenders = []
    for path in sorted(E.rglob("*.py")):
        rel = path.relative_to(E).as_posix()
        if rel in _ALLOWED:
            continue
        for i, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if _SWITCH.search(code):
                offenders.append(f"{rel}:{i}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
