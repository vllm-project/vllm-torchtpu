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
"""MiniMax M3 model plan: profile names resolve and import, and the default
plan matches its snapshot."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.minimax_m3 import experimental
from vllm_torchtpu.models.minimax_m3.experimental import plan, profiles, variants

_EXPERIMENTAL = Path(experimental.__file__).parent
_SNAPSHOT = _EXPERIMENTAL / "validation" / "plan_snapshot.json"


def _config(
    *,
    tp=8,
    dp=1,
    pcp=1,
    dcp=1,
    ep=True,
    spec=True,
    kv_cache_dtype="fp8",
    additional=None,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            enable_expert_parallel=ep,
        ),
        speculative_config=SimpleNamespace(method="dspark") if spec else None,
        cache_config=SimpleNamespace(cache_dtype=kv_cache_dtype),
        additional_config=additional if additional is not None else {},
    )


def test_every_profile_pins_every_slot_with_known_variants():
    assert profiles.DEFAULT_PROFILE in profiles.PROFILES
    for name, slots in profiles.PROFILES.items():
        assert set(slots) == set(variants.VARIANTS), name
        for slot, choices in slots.items():
            assert choices, (name, slot)
            for choice in choices:
                assert choice in variants.VARIANTS[slot], (name, slot, choice)


@pytest.mark.parametrize(
    "slot,name",
    [
        (s, n)
        for s, table in variants.VARIANTS.items()
        for n, v in table.items()
        if isinstance(v.impl, str) and variants._is_target(v.impl)
    ],
)
def test_every_import_variant_resolves(slot, name):
    assert callable(variants.VARIANTS[slot][name].load())


def test_registered_classes_match_the_catalog():
    assert variants.VARIANTS["model"]["msa_sparse"].impl == experimental._MODEL
    assert variants.VARIANTS["draft"]["dspark"].impl == experimental._DSPARK_MODEL


@pytest.mark.parametrize("name", sorted(profiles.PROFILES))
def test_every_profile_resolves(name):
    resolved = plan.resolve_plan(_config(additional={"model_plan": {"profile": name}}))
    assert set(resolved) == set(variants.VARIANTS)


def test_default_plan_matches_snapshot():
    """A change of the default selection shows as a diff of the snapshot."""
    snapshot = json.loads(_SNAPSHOT.read_text())
    got = {
        case: plan.resolve_plan(_config(**entry["config"]))
        for case, entry in snapshot.items()
    }
    want = {case: entry["plan"] for case, entry in snapshot.items()}
    assert got == want, json.dumps(got, indent=1, sort_keys=True)


def test_profile_selection():
    assert plan.profile_name(_config()) == profiles.DEFAULT_PROFILE
    assert plan.profile_name(SimpleNamespace()) == profiles.DEFAULT_PROFILE
    assert plan.profile_name(_config(additional={"model_plan": {}})) == (
        profiles.DEFAULT_PROFILE
    )
    for bad in ({"profile": "nope"}, {"profle": "default"}, "default"):
        with pytest.raises(ValueError):
            plan.profile_name(_config(additional={"model_plan": bad}))


@pytest.fixture
def fresh_plan():
    plan.reset_for_test()
    yield
    plan.reset_for_test()


def _profile(name):
    return _config(additional={"model_plan": {"profile": name}})


def test_knobs_read_defaults_before_activation(fresh_plan):
    for slot, knob in variants.KNOBS.items():
        assert plan.value(slot) == knob.default, slot
    assert plan.active_profile() is None


def test_activate_sets_the_knobs(fresh_plan):
    plan.activate(_profile("agentx-mixed"))
    assert plan.active_profile() == "agentx-mixed"
    assert plan.value("sp_mode") == "full"
    assert plan.value("msa_prefill_block_q") == "16"
    assert plan.value("fp8_split_max_rows") == 96
    assert plan.value("dcp_exchange_sc") == ""  # not in the mixed recipe
    # The same plan again is fine (config hook, model and draft all call it).
    plan.activate(_profile("agentx-mixed"))


def test_activate_refuses_a_change_of_a_read_knob(fresh_plan):
    assert plan.value("sp_mode") == "off"
    with pytest.raises(RuntimeError, match="sp_mode"):
        plan.activate(_profile("agentx-disagg-prefill"))
    plan.reset_for_test()
    plan.activate(_profile("agentx-disagg-prefill"))
    with pytest.raises(RuntimeError, match="changes knobs"):
        plan.activate(_profile("default"))


def test_activate_accepts_reads_it_does_not_change(fresh_plan):
    assert plan.value("fp8_linears") is True
    plan.activate(_profile("agentx-disagg-decode"))
    assert plan.value("sp_mode") == "full"


def test_pin_value(fresh_plan, monkeypatch):
    with monkeypatch.context() as mp:
        plan.pin_value("sp_mode", "attn", mp)
        plan.pin_value("fp8_split_max_rows", "48", mp)
        plan.pin_value("dcp_exchange_async", "1", mp)
        plan.pin_value("msa_prefill_k1", " split16 ", mp)  # text: as given
        assert plan.value("sp_mode") == "attn"
        assert plan.value("fp8_split_max_rows") == 48
        assert plan.value("dcp_exchange_async") is True
        assert plan.value("msa_prefill_k1") == " split16 "
        plan.pin_value("sp_mode", None, mp)
        assert plan.value("sp_mode") == "off"
    assert plan.value("fp8_split_max_rows") == 0
    with pytest.raises(ValueError):
        plan.pin_value("sp_mode", "sideways", monkeypatch)
    with pytest.raises(KeyError):
        plan.pin_value("no_such_knob", "1", monkeypatch)


def test_activate_from_the_current_vllm_config(fresh_plan, monkeypatch):
    import vllm.config

    config = _profile("agentx-mixed")
    config.model_config = SimpleNamespace(
        architectures=["MiniMaxM3SparseForConditionalGeneration"]
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    assert plan.value("sp_mode") == "full"
    assert plan.active_profile() == "agentx-mixed"


def test_other_models_current_config_does_not_activate(fresh_plan, monkeypatch):
    import vllm.config

    config = _profile("agentx-mixed")
    config.model_config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    assert plan.value("sp_mode") == "off"
    assert plan.active_profile() is None


def test_legacy_env_vars_warn_once(fresh_plan, monkeypatch, caplog):
    monkeypatch.setenv("TPU_MINIMAX_M3_SP_MODE", "full")
    monkeypatch.setenv("TPU_MINIMAX_M3_NO_SUCH", "1")
    monkeypatch.setattr(plan, "_warned_env", False)
    warnings = []
    monkeypatch.setattr(
        plan.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    plan.activate(_config())
    plan.activate(_config())
    assert len(warnings) == 1, warnings
    assert "TPU_MINIMAX_M3_NO_SUCH, TPU_MINIMAX_M3_SP_MODE" in warnings[0]
    assert "model_plan" in warnings[0]
    # Ignored: the default profile's value.
    assert plan.value("sp_mode") == "off"


def test_page_table_entry_bytes():
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import page_table
    from vllm_torchtpu.page_table_entries import (
        page_table_entry_bytes,
        register_page_table_entry_bytes,
    )

    register_page_table_entry_bytes(
        experimental._PAGE_TABLE_ENTRY_BYTES, *experimental._ARCHITECTURES
    )
    for name, want in (
        ("default", 4),
        ("agentx-disagg-prefill", 2),
        ("agentx-mixed", 4),
    ):
        config = _profile(name)
        config.model_config = SimpleNamespace(
            architectures=list(experimental._ARCHITECTURES)
        )
        assert page_table.entry_bytes(config) == want
        assert page_table_entry_bytes(config) == want
    config = _profile("agentx-disagg-prefill")
    config.model_config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    assert page_table_entry_bytes(config) == 4
