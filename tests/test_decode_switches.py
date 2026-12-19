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
resolved paths out, and the refusal for an unknown path."""

import pytest

from vllm_torchtpu import decode_switches as ds

OTHER = "TPU_OTHER_PARENT"
TABLE = (
    ds.Path("fast_a", ds.FAST_PATHS, "a"),
    ds.Path("fast_b", ds.FAST_PATHS, "b"),
    ds.Path("other_c", OTHER, "c"),
)
ALL = {"fast_a", "fast_b", "other_c"}
ON = {ds.FAST_PATHS: True, OTHER: True}


def test_the_path_table_names_are_short_lowercase_and_unique():
    names = [p.name for p in ds.PATHS]
    assert len(names) == len(set(names))
    assert all(
        n == n.lower() and " " not in n and "," not in n and len(n) <= 20 for n in names
    )


def test_every_path_has_a_parent_that_get_reads():
    assert all(p.parent in ds.PARENTS for p in ds.PATHS)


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
    assert ds.resolve(parents, "", TABLE).paths == paths


@pytest.mark.parametrize("path", sorted(ALL))
def test_the_off_list_leaves_one_path_off(path):
    assert ds.resolve(ON, path, TABLE).paths == ALL - {path}


def test_the_off_list_takes_several_names_with_spaces():
    sw = ds.resolve(ON, " fast_a , other_c,", TABLE)
    assert sw.paths == {"fast_b"}


def test_an_unknown_name_in_the_off_list_refuses_with_the_valid_names():
    with pytest.raises(ValueError, match="unknown path.*fast_z") as err:
        ds.resolve(ON, "fast_a,fast_z", TABLE)
    for p in TABLE:
        assert f"{p.name} ({p.what})" in str(err.value)


def test_an_off_list_name_refuses_while_the_table_is_empty():
    with pytest.raises(ValueError, match=r"fast_a; valid paths: \(none\)"):
        ds.resolve(ON, "fast_a", ())


def test_path_refuses_a_name_outside_the_table():
    sw = ds.resolve(ON, "", TABLE)
    assert sw.path("fast_a")
    with pytest.raises(KeyError, match="fast_z"):
        sw.path("fast_z")


@pytest.mark.parametrize(
    "parents,off",
    [(ON, "fast_a"), ({ds.FAST_PATHS: False, OTHER: True}, "")],
    ids=["listed_off", "parent_off"],
)
def test_path_is_false_for_a_path_that_is_off(parents, off):
    sw = ds.resolve(parents, off, TABLE)
    assert sw.path("fast_a") is False
    assert sw.path("other_c") is True


@pytest.mark.parametrize("parent,paths", [("1", {"fast_a"}), ("0", set())])
def test_get_reads_the_switches_through_envs(monkeypatch, parent, paths):
    monkeypatch.setattr(ds, "PATHS", TABLE)
    monkeypatch.setattr(ds, "PARENTS", {**ds.PARENTS, OTHER: lambda: False})
    monkeypatch.setenv(ds.FAST_PATHS, parent)
    monkeypatch.setenv(ds.FAST_PATHS_OFF, "fast_b")
    assert ds.get().paths == paths


# The ragged exchange's paths.

EXCHANGE_PATHS = {"a2a_streamed_combine"}
RAGGED_ON = {name: name == ds.RAGGED_A2A for name in ds.PARENTS}
EXCHANGE_OF_THE_SWITCH = {
    "streamed_combine": True,
}


def _exchange(off=""):
    return ds.resolve(RAGGED_ON, off, ds.PATHS)


def test_the_exchange_turns_on_its_own_paths_only():
    assert _exchange().paths == EXCHANGE_PATHS
    assert {p.name for p in ds.PATHS if p.parent == ds.RAGGED_A2A} == EXCHANGE_PATHS
    off = {name: False for name in ds.PARENTS}
    assert not ds.resolve(off, "", ds.PATHS).paths & EXCHANGE_PATHS


def test_the_exchange_switch_sets_every_exchange_keyword():
    kw = ds.exchange_keywords(_exchange())
    assert kw == EXCHANGE_OF_THE_SWITCH


@pytest.mark.parametrize("path", sorted(EXCHANGE_PATHS))
def test_the_off_list_leaves_one_exchange_path_off(path):
    assert _exchange(path).paths == EXCHANGE_PATHS - {path}


def test_the_streamed_combine_off_reaches_the_op():
    kw = ds.exchange_keywords(_exchange("a2a_streamed_combine"))
    assert kw["streamed_combine"] is False
