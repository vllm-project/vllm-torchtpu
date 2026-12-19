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
"""Which decode paths the switches turn on: parent values and an off list in,
resolved paths out, the refusals for an unknown path or key, and the table's
owners and default-on conditions."""

import re
from types import SimpleNamespace

import pytest

from vllm_torchtpu.layers.adapter import decode_switches as ds

OTHER = "TPU_OTHER_PARENT"
WHEN = "a v7x decode A/B of Qwen3.5 shows no slower steps with it on"
TABLE = (
    ds.Path("fast_a", ds.FAST_PATHS, "a", "owner-a", WHEN),
    ds.Path("fast_b", ds.FAST_PATHS, "b", "owner-b", WHEN),
    ds.Path("other_c", OTHER, "c", "owner-c", WHEN),
)
ALL = {"fast_a", "fast_b", "other_c"}
ON = {ds.FAST_PATHS: True, OTHER: True}

# A GitHub handle, as SharedFeatures' TODO(<owner>) comments name owners.
_HANDLE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}")
# A TPU generation, as README.md names them (v5e, v5p, v6e, v7x).
_GENERATION = re.compile(r"\bv\d+[a-z]*\b")


def _paths_missing_owner_or_condition(paths) -> list[str]:
    """Paths whose owner is not a GitHub handle, or whose default-on
    condition names no TPU generation to time the path on."""
    return [
        p.name
        for p in paths
        if not _HANDLE.fullmatch(p.owner) or not _GENERATION.search(p.default_when)
    ]


def _config(section=None):
    additional = {} if section is None else {ds.SECTION: section}
    return SimpleNamespace(additional_config=additional)


def test_the_path_table_names_are_short_lowercase_and_unique():
    names = [p.name for p in ds.PATHS]
    assert len(names) == len(set(names))
    assert all(
        n == n.lower() and " " not in n and "," not in n and len(n) <= 20 for n in names
    )


def test_every_path_has_a_parent_that_get_reads():
    assert all(p.parent in ds.PARENTS for p in ds.PATHS)


def test_every_path_names_its_owner_and_when_it_runs_by_default():
    assert _paths_missing_owner_or_condition(ds.PATHS) == []


def test_owner_and_condition_check_catches_a_missing_one():
    table = (
        *TABLE,
        ds.Path("no_owner", ds.FAST_PATHS, "d", "", WHEN),
        ds.Path("team_owner", ds.FAST_PATHS, "e", "tpu team", WHEN),
        ds.Path("no_condition", ds.FAST_PATHS, "f", "owner-f", ""),
        ds.Path("no_generation", ds.FAST_PATHS, "g", "owner-g", "once timed"),
    )
    assert _paths_missing_owner_or_condition(table) == [
        "no_owner",
        "team_owner",
        "no_condition",
        "no_generation",
    ]


@pytest.mark.parametrize(
    "parents,paths",
    [
        ({ds.FAST_PATHS: False, OTHER: False}, set()),
        ({ds.FAST_PATHS: True, OTHER: False}, {"fast_a", "fast_b"}),
        ({ds.FAST_PATHS: False, OTHER: True}, {"other_c"}),
        (ON, ALL),
    ],
)
def test_each_parent_turns_on_its_own_paths(parents, paths):
    assert ds.resolve(parents, [], TABLE).paths == paths


@pytest.mark.parametrize("path", sorted(ALL))
def test_the_off_list_leaves_one_path_off(path):
    assert ds.resolve(ON, [path], TABLE).paths == ALL - {path}


def test_the_off_list_takes_several_names():
    sw = ds.resolve(ON, ["fast_a", "other_c"], TABLE)
    assert sw.paths == {"fast_b"}


@pytest.mark.parametrize("bad", ["fast_z", " fast_a", "", 3])
def test_an_unknown_name_in_the_off_list_refuses_with_the_valid_names(bad):
    match = f"off names unknown path\\(s\\) {re.escape(repr(bad))}; valid"
    with pytest.raises(ValueError, match=match) as err:
        ds.resolve(ON, ["fast_a", bad], TABLE)
    for p in TABLE:
        assert f"{p.name} ({p.what})" in str(err.value)


def test_an_off_list_name_refuses_while_the_table_is_empty():
    with pytest.raises(ValueError, match=r"'fast_a'; valid paths: \(none\)"):
        ds.resolve(ON, ["fast_a"], ())


def test_path_refuses_a_name_outside_the_table():
    sw = ds.resolve(ON, [], TABLE)
    assert sw.path("fast_a")
    with pytest.raises(KeyError, match="fast_z"):
        sw.path("fast_z")


@pytest.mark.parametrize(
    "parents,off",
    [(ON, ["fast_a"]), ({ds.FAST_PATHS: False, OTHER: True}, [])],
    ids=["listed_off", "parent_off"],
)
def test_path_is_false_for_a_path_that_is_off(parents, off):
    sw = ds.resolve(parents, off, TABLE)
    assert sw.path("fast_a") is False
    assert sw.path("other_c") is True


@pytest.mark.parametrize(
    "section,paths",
    [
        ({"enabled": True, "off": ["fast_b"]}, {"fast_a"}),
        ({"enabled": True}, {"fast_a", "fast_b"}),
        ({"enabled": False, "off": ["fast_b"]}, set()),
        ({}, set()),
        (None, set()),
    ],
)
def test_get_reads_the_section_of_the_config(monkeypatch, section, paths):
    monkeypatch.setattr(ds, "PATHS", TABLE)
    monkeypatch.setattr(ds, "PARENTS", {**ds.PARENTS, OTHER: lambda _: False})
    assert ds.get(_config(section)).paths == paths


def test_get_without_a_config_takes_the_section_defaults(monkeypatch):
    monkeypatch.setattr(ds, "PATHS", TABLE)
    monkeypatch.setattr(ds, "PARENTS", {**ds.PARENTS, OTHER: lambda _: True})
    assert ds.get(None).paths == {"other_c"}


@pytest.mark.parametrize(
    "section,match",
    [
        ({"enabled": True, "of": ["fast_a"]}, r"unknown keys \['of'\]"),
        ({"enabled": 1}, "enabled must be a bool"),
        ({"off": "fast_a"}, "off must be a list"),
        ("on", "must be a JSON object"),
        ({"off": ["fast_z"]}, "off names unknown path.*fast_z"),
    ],
)
def test_get_refuses_a_malformed_section(monkeypatch, section, match):
    monkeypatch.setattr(ds, "PATHS", TABLE)
    monkeypatch.setattr(ds, "PARENTS", {**ds.PARENTS, OTHER: lambda _: False})
    with pytest.raises(ValueError, match=match):
        ds.get(_config(section))


_BATCHED_RPA_FAST_PATHS = {"interior_blocks", "full_block_copies"}


@pytest.mark.parametrize(
    "env,section,paths",
    [
        ({}, None, set()),
        ({"TPU_BATCHED_RPA_VERIFY_BLOCK": "window"}, None, {"draft_one_query"}),
        ({}, {"enabled": True}, _BATCHED_RPA_FAST_PATHS),
        (
            {},
            {"enabled": True, "off": ["interior_blocks"]},
            _BATCHED_RPA_FAST_PATHS - {"interior_blocks"},
        ),
    ],
)
def test_the_table_paths_follow_their_parent_switches(monkeypatch, env, section, paths):
    monkeypatch.delenv("TPU_BATCHED_RPA_VERIFY_BLOCK", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    batched_rpa = _BATCHED_RPA_FAST_PATHS | {"draft_one_query"}
    assert ds.get(_config(section)).paths & batched_rpa == paths


def test_the_off_list_leaves_draft_one_query_off(monkeypatch):
    monkeypatch.setenv("TPU_BATCHED_RPA_VERIFY_BLOCK", "window")
    sw = ds.get(_config({"off": ["draft_one_query"]}))
    assert not sw.path("draft_one_query")


@pytest.mark.parametrize("value", ["windows", "4096,4", ""])
def test_an_invalid_verify_block_refuses_when_the_switches_resolve(monkeypatch, value):
    monkeypatch.setenv("TPU_BATCHED_RPA_VERIFY_BLOCK", value)
    with pytest.raises(ValueError, match="TPU_BATCHED_RPA_VERIFY_BLOCK"):
        ds.get(_config())


@pytest.mark.parametrize(
    "env,section,on",
    [
        ({}, {"enabled": True}, True),
        ({}, {"enabled": True, "off": ["embed_rows"]}, False),
        # TPU_DP_VOCAB_PARALLEL alone keeps its reduce-scatter lookup.
        ({"TPU_DP_VOCAB_PARALLEL": "1"}, None, False),
        ({}, None, False),
    ],
)
def test_fast_paths_turn_on_embed_rows(monkeypatch, env, section, on):
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert ds.get(_config(section)).path("embed_rows") is on


GDN_PATHS = {
    "gdn_window_tile",
    "gdn_packed",
    "gdn_single_launch",
    "gdn_paired_heads",
}


def test_fast_paths_turn_on_the_gdn_paths_and_the_off_list_leaves_each_off():
    only_fast = {name: name == ds.FAST_PATHS for name in ds.PARENTS}
    on = ds.resolve(only_fast, [], ds.PATHS).paths
    assert on >= GDN_PATHS
    off = {name: False for name in ds.PARENTS}
    assert not GDN_PATHS & ds.resolve(off, [], ds.PATHS).paths
    for path in GDN_PATHS:
        assert ds.resolve(only_fast, [path], ds.PATHS).paths == on - {path}


# The ragged exchange's paths.

EXCHANGE_PATHS = {"a2a_streamed_combine"}
RAGGED_ON = {name: name == ds.RAGGED_A2A for name in ds.PARENTS}
EXCHANGE_OF_THE_SWITCH = {
    "streamed_combine": True,
}


def _exchange(off=()):
    return ds.resolve(RAGGED_ON, list(off), ds.PATHS)


def test_the_exchange_turns_on_its_own_paths_only():
    assert _exchange().paths == EXCHANGE_PATHS
    assert {p.name for p in ds.PATHS if p.parent == ds.RAGGED_A2A} == EXCHANGE_PATHS
    off = {name: False for name in ds.PARENTS}
    assert not ds.resolve(off, [], ds.PATHS).paths & EXCHANGE_PATHS


@pytest.mark.parametrize("ragged,paths", [("0", set()), ("1", EXCHANGE_PATHS)])
def test_get_reads_the_exchange_parent_from_its_env_var(monkeypatch, ragged, paths):
    monkeypatch.setenv(ds.RAGGED_A2A, ragged)
    assert ds.get(_config()).paths == paths
    assert ds.get(None).paths == paths


def test_the_sections_off_list_leaves_an_exchange_path_off(monkeypatch):
    monkeypatch.setenv(ds.RAGGED_A2A, "1")
    sw = ds.get(_config({"off": ["a2a_streamed_combine"]}))
    assert sw.paths == EXCHANGE_PATHS - {"a2a_streamed_combine"}


def test_the_exchange_switch_sets_every_exchange_keyword():
    kw = ds.exchange_keywords(_exchange())
    assert kw == EXCHANGE_OF_THE_SWITCH


@pytest.mark.parametrize("path", sorted(EXCHANGE_PATHS))
def test_the_off_list_leaves_one_exchange_path_off(path):
    assert _exchange([path]).paths == EXCHANGE_PATHS - {path}


def test_the_streamed_combine_off_reaches_the_op():
    kw = ds.exchange_keywords(_exchange(["a2a_streamed_combine"]))
    assert kw["streamed_combine"] is False
