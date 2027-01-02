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
"""Hy4-Flash's settings: the profile table, the user's section, what the
config hook writes for the workers, and the process's installed settings."""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.hy_v4_flash import settings

_FLAG = "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment"

# What each profile resolves to on a v6e-8 (TP size 8) served with the
# SparseCore overlap flag.
_BASE = {
    "sequence_parallel": False,
    "sp_latent_moe": True,
    "dfly_skip_drafts": False,
    "dfly_skip_below": 0.15,
    "dfly_tree": False,
    "dfly_tree_max_context": 0,
    "dfly_memory": False,
    "dfly_memory_sc": True,
    "window_kv": False,
    "dsa_kv_shards": 0,
    "indexpool_sc_single_buffer": False,
    "indexpool_verify_pages": 1,
    "indexpool_split_verify": 0,
    "indexpool_fp8": False,
    "dfly_shard_compact": 0,
    "dfly_shard_compact_windows": 0,
    "indexpool_sc_share": 10,
    "dsa_sc_compact": 2,
    "dsa_sc_compact_min_tokens": 16,
    "dfly_int8_head": True,
    "dsa_shard_skip": True,
    "vocab_parallel_verify": True,
    "sparse_core_overlap": True,
    "dfly_weights": "",
    "dfly_dump": "",
}
_CHAT = {
    "sequence_parallel": True,
    "sp_latent_moe": True,
    "dfly_skip_drafts": True,
    "dfly_skip_below": 0.0,
    "dfly_tree": True,
    "dfly_tree_max_context": 4096,
    "dfly_memory": False,
    "dfly_memory_sc": True,
    "window_kv": False,
    "dsa_kv_shards": 0,
    "indexpool_sc_single_buffer": False,
    "indexpool_verify_pages": 1,
    "indexpool_split_verify": 0,
    "indexpool_fp8": False,
    "dfly_shard_compact": 0,
    "dfly_shard_compact_windows": 0,
    "indexpool_sc_share": 10,
    "dsa_sc_compact": 2,
    "dsa_sc_compact_min_tokens": 32,
    "dfly_int8_head": True,
    "dsa_shard_skip": True,
    "vocab_parallel_verify": True,
    "sparse_core_overlap": True,
    "dfly_weights": "",
    "dfly_dump": "",
}
_AGENT = {
    "sequence_parallel": True,
    "sp_latent_moe": True,
    "dfly_skip_drafts": True,
    "dfly_skip_below": 0.0,
    "dfly_tree": False,
    "dfly_tree_max_context": 0,
    "dfly_memory": False,
    "dfly_memory_sc": True,
    "window_kv": True,
    "dsa_kv_shards": 8,
    "indexpool_sc_single_buffer": True,
    "indexpool_verify_pages": 4,
    "indexpool_split_verify": 16384,
    "indexpool_fp8": True,
    "dfly_shard_compact": 16,
    "dfly_shard_compact_windows": 16384,
    "indexpool_sc_share": 10,
    "dsa_sc_compact": 2,
    "dsa_sc_compact_min_tokens": 16,
    "dfly_int8_head": True,
    "dsa_shard_skip": True,
    "vocab_parallel_verify": True,
    "sparse_core_overlap": True,
    "dfly_weights": "",
    "dfly_dump": "",
}


def _build(raw=None, tp_size=8, sparse_core_overlap=True):
    return settings.build(raw, tp_size=tp_size, sparse_core_overlap=sparse_core_overlap)


def _config(section=None, tp_size=8):
    extra = {} if section is None else {settings.SECTION: section}
    return SimpleNamespace(
        additional_config=extra,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        (None, _BASE),
        ({}, _BASE),
        ({"profile": "chat"}, _CHAT),
        ({"profile": "agent"}, _AGENT),
    ],
)
def test_each_profile_resolves_to_its_row_of_the_table(raw, want):
    got = settings.to_dict(_build(raw))
    assert got == want
    # No bool passes for an int, nor an int for the float.
    assert {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in want.items()}


def test_every_setting_is_in_the_table():
    fields = {field.name for field in dataclasses.fields(settings.Settings)}
    assert fields == set(_BASE) == set(_CHAT) == set(_AGENT)
    assert set(settings.PROFILES) == {"base", *settings.USER_PROFILES}


@pytest.mark.parametrize("tp_size", [4, 8])
def test_the_agent_profile_splits_the_dsa_cache_over_the_tp_ranks(tp_size):
    assert settings.PROFILES["agent"].dsa_kv_shards == settings.PER_TP_RANK
    assert _build({"profile": "agent"}, tp_size=tp_size).dsa_kv_shards == tp_size
    assert _build({"profile": "chat"}, tp_size=tp_size).dsa_kv_shards == 0
    assert _build(None, tp_size=tp_size).dsa_kv_shards == 0


def test_the_paths_come_from_the_users_keys():
    got = _build(
        {"profile": "chat", "dfly_weights": "/w.safetensors", "dfly_dump": "/d"}
    )
    assert got == dataclasses.replace(
        _build({"profile": "chat"}), dfly_weights="/w.safetensors", dfly_dump="/d"
    )


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (
            {"profil": "chat"},
            r"unknown keys \['profil'\]; valid keys: "
            r"\['debug', 'dfly_dump', 'dfly_memory', 'dfly_weights', 'profile', "
            r"'resolved'\]",
        ),
        ({"dfly_tree": True}, "unknown keys"),
        ({"dfly_memory_sc": False}, "unknown keys"),
        (
            {"debug": {"dfly_memory": True}},
            r"hy4_flash.debug has unknown keys "
            r"\['dfly_memory'\]; valid keys: \['dfly_int8_head', "
            r"'dfly_memory_sc', 'dfly_tree', 'dsa_sc_compact', 'dsa_shard_skip', "
            r"'sequence_parallel', 'sp_latent_moe', 'vocab_parallel_verify'\]",
        ),
        ({"debug": {"window_kv": True}}, "hy4_flash.debug has unknown keys"),
        ({"profile": "base"}, r"profile must be one of \['chat', 'agent'\]"),
        ({"profile": "fast"}, "profile must be one of"),
        ({"profile": 1}, "profile must be one of"),
        ("chat", "must be a JSON object, got str"),
        ({"debug": True}, "hy4_flash.debug must be a JSON object, got bool"),
        ({"dfly_weights": 1}, "dfly_weights must be a str, got 1"),
        ({"dfly_dump": None}, "dfly_dump must be a str, got None"),
        ({"profile": "chat", "dfly_memory": 1}, "dfly_memory must be a bool, got 1"),
        ({"dfly_memory": "true"}, "dfly_memory must be a bool, got 'true'"),
        ({"debug": {"dfly_memory_sc": 0}}, "debug.dfly_memory_sc must be a bool"),
        ({"debug": {"dfly_tree": "off"}}, "debug.dfly_tree must be a bool"),
        ({"debug": {"sequence_parallel": 0}}, "debug.sequence_parallel must be a bool"),
        ({"debug": {"dfly_int8_head": 1}}, "debug.dfly_int8_head must be a bool"),
        ({"debug": {"sp_latent_moe": "false"}}, "debug.sp_latent_moe must be a bool"),
        ({"debug": {"dsa_sc_compact": True}}, "debug.dsa_sc_compact must be a int"),
        ({"debug": {"dsa_sc_compact": "1"}}, "debug.dsa_sc_compact must be a int"),
        ({"debug": {"dsa_sc_compact": 3}}, "dsa_sc_compact must be 0, 1 or 2, got 3"),
        ({"debug": {"dsa_sc_compact": -1}}, "dsa_sc_compact must not be negative"),
    ],
)
def test_unknown_keys_and_wrong_types_raise(raw, match):
    with pytest.raises(ValueError, match=match):
        _build(raw)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("dsa_shard_skip", False),
        ("vocab_parallel_verify", False),
        ("sp_latent_moe", False),
        ("dsa_sc_compact", 0),
        ("dsa_sc_compact", 1),
        ("dfly_memory_sc", False),
    ],
)
@pytest.mark.parametrize("profile", ["chat", "agent", None])
def test_debug_sets_one_escape_hatch_and_nothing_else(profile, name, value):
    raw = {} if profile is None else {"profile": profile}
    got = _build({**raw, "debug": {name: value}})
    assert got == dataclasses.replace(_build(raw), **{name: value})
    assert getattr(_build(raw), name) != value


def test_the_escape_hatches_have_one_value_in_every_profile():
    assert set(settings.PROFILE_DEBUG_KEYS) < set(settings.DEBUG_KEYS)
    for name in set(settings.DEBUG_KEYS) - set(settings.PROFILE_DEBUG_KEYS):
        assert len({getattr(row, name) for row in settings.PROFILES.values()}) == 1


@pytest.mark.parametrize(
    ("profile", "debug"),
    [
        # A chat-profile server without the second path.
        ("chat", {"dfly_tree": False}),
        ("chat", {"sequence_parallel": False}),
        ("chat", {"dfly_tree": False, "sequence_parallel": False}),
        ("agent", {"sequence_parallel": False}),
        (None, {"sequence_parallel": True}),
        # The profile's own value changes nothing.
        ("chat", {"dfly_tree": True, "sequence_parallel": True}),
        ("agent", {"dfly_tree": False}),
    ],
)
def test_debug_replaces_a_profiles_second_path_or_sequence_parallelism(profile, debug):
    raw = {} if profile is None else {"profile": profile}
    got = _build({**raw, "debug": debug})
    assert got == dataclasses.replace(_build(raw), **debug)
    for name, value in debug.items():
        assert getattr(got, name) is value


@pytest.mark.parametrize(
    ("raw", "error", "match"),
    [
        (
            {"debug": {"dfly_tree": True}},
            NotImplementedError,
            "dfly_tree cuts second paths by their survival, so it needs "
            "dfly_skip_drafts",
        ),
        (
            {"profile": "agent", "debug": {"dfly_tree": True}},
            NotImplementedError,
            "window_kv doesn't run with dfly_tree",
        ),
    ],
)
def test_check_validates_a_profile_with_its_debug_overrides(raw, error, match):
    with pytest.raises(error, match=match):
        _build(raw)


@pytest.mark.parametrize("profile", ["chat", "agent"])
def test_the_token_memory_is_a_users_key_on_a_profile_that_skips_drafts(profile):
    for asked in (True, False):
        got = _build({"profile": profile, "dfly_memory": asked})
        want = dataclasses.replace(_build({"profile": profile}), dfly_memory=asked)
        assert got == want and got.dfly_memory is asked and got.dfly_memory_sc
    # Off by default, in every profile.
    assert not any(row.dfly_memory for row in settings.PROFILES.values())


def test_the_token_memory_needs_a_profile_that_skips_drafts():
    with pytest.raises(
        NotImplementedError,
        match=r"dfly_memory routes drafts by their survival, so it needs "
        r"dfly_skip_drafts: set hy4_flash.profile to one of \['chat', 'agent'\]",
    ):
        _build({"dfly_memory": True})
    assert not _build({"dfly_memory": False}).dfly_memory


@pytest.mark.parametrize("overlap", [True, False])
def test_the_memory_search_setting_stays_without_the_overlap_flag(overlap):
    # The proposer searches on the TensorCore where the chip has no
    # SparseCores; the overlap flag changes nothing here.
    raw = {"profile": "chat", "dfly_memory": True}
    assert _build(raw, sparse_core_overlap=overlap).dfly_memory_sc is True
    raw["debug"] = {"dfly_memory_sc": False}
    assert _build(raw, sparse_core_overlap=overlap).dfly_memory_sc is False


@pytest.mark.parametrize(
    ("memory", "num_speculative_tokens", "want"),
    [
        (False, 5, 5),
        (False, 7, 7),
        (True, 5, 5),
        (True, 7, 7),
        (True, 8, 7),
        (True, 13, 7),
    ],
)
def test_the_drafter_proposes_at_most_7_drafts(memory, num_speculative_tokens, want):
    assert settings.MAX_DRAFTER_DRAFTS == 7
    served = _build({"profile": "chat", "dfly_memory": memory})
    assert settings.drafter_drafts(served, num_speculative_tokens) == want


@pytest.mark.parametrize("num_speculative_tokens", [8, 13])
@pytest.mark.parametrize("raw", [None, {"profile": "chat"}, {"profile": "agent"}])
def test_more_than_7_drafts_need_the_token_memory(raw, num_speculative_tokens):
    with pytest.raises(
        ValueError,
        match="proposes at most 7 drafts, not num_speculative_tokens="
        f"{num_speculative_tokens}; .* set hy4_flash.dfly_memory to true",
    ):
        settings.drafter_drafts(_build(raw), num_speculative_tokens)


def test_debug_turns_the_int8_head_off_where_no_draft_is_skipped():
    assert _build({"debug": {"dfly_int8_head": False}}).dfly_int8_head is False


def _replaced(profile, **changes):
    return dataclasses.replace(_build({"profile": profile}), **changes)


@pytest.mark.parametrize(
    ("served", "tp_size", "error", "match"),
    [
        (
            _replaced("chat", dfly_skip_drafts=False),
            8,
            NotImplementedError,
            "dfly_tree cuts second paths by their survival, so it needs "
            "dfly_skip_drafts",
        ),
        (
            _replaced(
                "chat", dfly_memory=True, dfly_skip_drafts=False, dfly_tree=False
            ),
            8,
            NotImplementedError,
            "dfly_memory routes drafts by their survival, so it needs dfly_skip_drafts",
        ),
        (
            _replaced("chat", dfly_int8_head=False),
            8,
            NotImplementedError,
            "dfly_skip_drafts reads the int8 head's probabilities, so it needs "
            "dfly_int8_head",
        ),
        (
            _replaced("agent", dfly_tree=True),
            8,
            NotImplementedError,
            "window_kv doesn't run with dfly_tree",
        ),
        (
            _replaced("agent"),
            4,
            ValueError,
            "dsa_kv_shards must be the TP size and needs window_kv",
        ),
        (
            _replaced("agent", window_kv=False),
            8,
            ValueError,
            "dsa_kv_shards must be the TP size and needs window_kv",
        ),
    ],
)
def test_refuses_the_combinations_the_model_does_not_run(served, tp_size, error, match):
    with pytest.raises(error, match=match):
        settings.check(served, tp_size)


def test_takes_the_profiles_and_an_unsharded_cache_at_any_tp_size():
    for raw in (None, {"profile": "chat"}, {"profile": "agent"}):
        for tp_size in (1, 2, 8):
            settings.check(_build(raw, tp_size=tp_size), tp_size)


@pytest.mark.parametrize("profile", ["chat", "agent"])
def test_refuses_a_section_that_skips_drafts_without_the_int8_head(profile):
    raw = {"profile": profile, "debug": {"dfly_int8_head": False}}
    with pytest.raises(NotImplementedError, match="remove hy4_flash.debug"):
        _build(raw)


@pytest.mark.parametrize(
    ("args", "overlap"),
    [
        ("", False),
        (f"{_FLAG}=true", True),
        (f"{_FLAG}=false", False),
        (f"--a=1 {_FLAG}=true", True),
    ],
)
def test_resolve_lowers_the_sparse_core_paths_without_the_overlap_flag(
    monkeypatch, args, overlap
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", args)
    got = settings.resolve(_config({"profile": "agent"}))
    assert got.sparse_core_overlap is overlap
    assert got.indexpool_sc_share == (10 if overlap else 0)
    assert got.dsa_sc_compact == (2 if overlap else 1)
    want = dict(_AGENT, sparse_core_overlap=overlap)
    want.update(indexpool_sc_share=got.indexpool_sc_share)
    want.update(dsa_sc_compact=got.dsa_sc_compact)
    assert settings.to_dict(got) == want


def test_without_the_flag_a_lower_compaction_setting_stays():
    for asked in (0, 1):
        got = _build({"debug": {"dsa_sc_compact": asked}}, sparse_core_overlap=False)
        assert got.dsa_sc_compact == asked


@pytest.mark.parametrize(
    "section",
    [
        None,
        {"profile": "chat", "dfly_weights": "/w.safetensors"},
        {"profile": "agent", "debug": {"dsa_sc_compact": 1}},
        {
            "profile": "chat",
            "dfly_memory": True,
            "debug": {"dfly_tree": False, "sequence_parallel": False},
        },
    ],
)
def test_resolve_writes_the_settings_and_is_idempotent(monkeypatch, section):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{_FLAG}=true")
    config = _config(None if section is None else dict(section))
    first = settings.resolve(config)
    written = json.loads(json.dumps(config.additional_config))
    assert written[settings.SECTION] == {
        **(section or {}),
        settings.RESOLVED: settings.to_dict(first),
    }
    assert settings.from_config(config) == first
    # Resolving the resolved section changes nothing.
    assert settings.resolve(config) == first
    assert config.additional_config == written
    # The settings come from the user's keys: a stale `resolved` is replaced.
    config.additional_config[settings.SECTION][settings.RESOLVED] = {"stale": 1}
    assert settings.resolve(config) == first
    assert config.additional_config == written


@pytest.mark.parametrize("profile", [None, "chat", "agent"])
def test_workers_read_the_settings_from_a_json_copy_of_the_config(monkeypatch, profile):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "")
    section = {"dfly_dump": "/tmp/dump"}
    if profile is not None:
        section["profile"] = profile
    config = _config(section, tp_size=4)
    resolved = settings.resolve(config)
    copy = SimpleNamespace(
        additional_config=json.loads(json.dumps(config.additional_config))
    )
    got = settings.from_config(copy)
    assert got == resolved
    assert settings.to_dict(got) == settings.to_dict(resolved)
    assert type(got.dfly_skip_below) is float


def test_from_config_needs_the_resolved_section():
    for extra in ({}, {settings.SECTION: {"profile": "chat"}}):
        with pytest.raises(ValueError, match="config hook .* didn't run"):
            settings.from_config(SimpleNamespace(additional_config=extra))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d.pop("window_kv"), r"resolved lacks \['window_kv'\]"),
        (lambda d: d.update(extra=1), r"resolved has unknown keys \['extra'\]"),
        (lambda d: d.update(window_kv=1), "resolved.window_kv must be a bool"),
        (lambda d: d.pop("dfly_memory"), r"resolved lacks \['dfly_memory'\]"),
        (lambda d: d.update(dfly_memory=1), "resolved.dfly_memory must be a bool"),
        (
            lambda d: d.update(dfly_memory_sc="yes"),
            "resolved.dfly_memory_sc must be a bool",
        ),
        (
            lambda d: d.update(dsa_kv_shards=True),
            "resolved.dsa_kv_shards must be a int",
        ),
        (lambda d: d.update(dsa_kv_shards=-1), "dsa_kv_shards must not be negative"),
        (lambda d: d.update(dfly_skip_below="0"), "dfly_skip_below must be a float"),
        (lambda d: d.update(dfly_weights=None), "dfly_weights must be a str"),
    ],
)
def test_from_dict_takes_only_a_whole_well_typed_dict(change, match):
    resolved = dict(_AGENT)
    assert settings.from_dict(resolved) == _build({"profile": "agent"})
    change(resolved)
    with pytest.raises(ValueError, match=match):
        settings.from_dict(resolved)


def test_from_dict_takes_an_int_for_the_float():
    got = settings.from_dict(dict(_CHAT, dfly_skip_below=0))
    assert got.dfly_skip_below == 0.0 and type(got.dfly_skip_below) is float


def test_active_needs_installed_settings(monkeypatch):
    monkeypatch.setattr(settings, "_active", None)
    with pytest.raises(RuntimeError, match="aren't installed in this process"):
        settings.active()
    served = _build({"profile": "chat"})
    settings.install(served)
    assert settings.active() is served


def test_the_runner_setup_installs_the_configs_settings(monkeypatch):
    from vllm_torchtpu.models import hy_v4_flash
    from vllm_torchtpu.models.hy_v4_flash import hooks

    calls = []
    monkeypatch.setattr(hooks, "register_cache_key", lambda: calls.append("key"))
    monkeypatch.setattr(settings, "_active", None)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{_FLAG}=true")
    config = _config({"profile": "agent"})
    resolved = settings.resolve(config)

    hy_v4_flash._setup_runner(config)

    assert settings.active() == resolved and calls == ["key"]


def test_the_section_is_part_of_the_compile_cache_key():
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert settings.SECTION not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_the_token_memory_changes_the_section_the_cache_key_hashes(monkeypatch):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{_FLAG}=true")
    sections = []
    for memory in (False, True):
        config = _config({"profile": "chat", "dfly_memory": memory})
        settings.resolve(config)
        sections.append(config.additional_config[settings.SECTION])
    assert [s[settings.RESOLVED]["dfly_memory"] for s in sections] == [False, True]
    assert sections[0] != sections[1]
