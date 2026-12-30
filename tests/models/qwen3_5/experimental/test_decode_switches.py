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

from vllm_torchtpu.models.qwen3_5.experimental import decode_switches as ds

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


def _config(section=None, exchange=None):
    additional = {} if section is None else {ds.SECTION: section}
    if exchange is not None:
        additional[ds.EXCHANGE] = exchange
    return SimpleNamespace(additional_config=additional)


# The smallest exchange section: it arms the exchange.
EXCHANGE_ON = {"skip_padded_tokens": True}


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


_BATCHED_RPA_FAST_PATHS = {
    "verify_window",
    "draft_one_query",
    "interior_blocks",
    "full_block_copies",
}


@pytest.mark.parametrize(
    "section,paths",
    [
        (None, set()),
        ({"enabled": True}, _BATCHED_RPA_FAST_PATHS),
        (
            {"enabled": True, "off": ["interior_blocks"]},
            _BATCHED_RPA_FAST_PATHS - {"interior_blocks"},
        ),
        (
            {"enabled": True, "off": ["draft_one_query"]},
            _BATCHED_RPA_FAST_PATHS - {"draft_one_query"},
        ),
        (
            {"enabled": True, "off": ["verify_window", "draft_one_query"]},
            {"interior_blocks", "full_block_copies"},
        ),
    ],
)
def test_the_batched_rpa_paths_follow_the_section(section, paths):
    """The verify-window kernel and the batched RPA paths come from the
    section alone, so every process that holds the config takes the same."""
    assert ds.get(_config(section)).paths & _BATCHED_RPA_FAST_PATHS == paths


def test_draft_one_query_needs_the_verify_window():
    with pytest.raises(ValueError, match="draft_one_query needs verify_window"):
        ds.get(_config({"enabled": True, "off": ["verify_window"]}))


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


def test_every_gdn_path_sets_one_gdn_kernel_keyword():
    keyed = [path for keywords in ds.GDN_KEYWORDS.values() for path in keywords]
    assert sorted(keyed) == sorted(GDN_PATHS)
    assert {p.parent for p in ds.PATHS if p.name in GDN_PATHS} == {ds.FAST_PATHS}


@pytest.mark.parametrize(
    "section,features",
    [
        (None, {}),
        ({"enabled": False}, {}),
        (
            {"enabled": True},
            {
                "gdn_kernel_options": (("window_tile", True),),
                "gdn_pooled_kernel_options": (
                    ("packed_tokens", True),
                    ("paired_heads", True),
                    ("single_launch", True),
                ),
            },
        ),
        (
            {"enabled": True, "off": ["gdn_window_tile", "gdn_packed"]},
            {
                "gdn_pooled_kernel_options": (
                    ("paired_heads", True),
                    ("single_launch", True),
                )
            },
        ),
        (
            {
                "enabled": True,
                "off": ["gdn_packed", "gdn_single_launch", "gdn_paired_heads"],
            },
            {"gdn_kernel_options": (("window_tile", True),)},
        ),
        (
            {"enabled": True, "off": ["gdn_single_launch"]},
            {
                "gdn_kernel_options": (("window_tile", True),),
                "gdn_pooled_kernel_options": (
                    ("packed_tokens", True),
                    ("paired_heads", True),
                ),
            },
        ),
        (
            {"enabled": True, "off": ["gdn_paired_heads"]},
            {
                "gdn_kernel_options": (("window_tile", True),),
                "gdn_pooled_kernel_options": (
                    ("packed_tokens", True),
                    ("single_launch", True),
                ),
            },
        ),
    ],
)
def test_the_gdn_paths_on_become_gdn_kernel_features(section, features):
    # The other parent switches do not count: the GDN paths read the section.
    assert ds.gdn_kernel_features(_config(section, EXCHANGE_ON)) == features


def test_gdn_kernel_features_refuse_an_unknown_path_in_the_off_list():
    with pytest.raises(ValueError, match="unknown path"):
        ds.gdn_kernel_features(_config({"enabled": True, "off": ["gdn_tiles"]}))


# The ragged exchange's paths.

EXCHANGE_PATHS = {
    "a2a_streamed_combine",
    "a2a_sorted_plan",
    "a2a_row_gather",
    "a2a_row_scatter",
    "a2a_send_rows_minor",
    "a2a_routing_dma",
    "a2a_plan_kernel",
    "a2a_unquantized",
    "a2a_owner_combine",
    "a2a_owner_tail",
    "a2a_fp8_dispatch",
    "a2a_route_plan",
    "a2a_sc_dispatch",
    "a2a_fp8_combine",
    "a2a_fused_expert_mlp",
    "a2a_weight_lookahead",
}
RAGGED_ON = {name: name == ds.EXCHANGE for name in ds.PARENTS}
EXCHANGE_OF_THE_SWITCH = {
    "row_gather": True,
    "row_scatter": True,
    "streamed_combine": True,
    "owner_combine": True,
    "sorted_plan": True,
    "owner_tail": True,
    "routing_dma": True,
    "send_index_rows_minor": True,
    "plan_kernel": True,
    "fp8_dispatch": True,
    "route_plan_kernel": True,
    "sc_dispatch": True,
    "fp8_combine": True,
    "fused_expert_mlp": True,
    "weight_lookahead": True,
}
# The ragged_a2a_moe keyword each exchange path sets, where it sets one.
KEYWORD_OF_PATH = {
    "a2a_streamed_combine": "streamed_combine",
    "a2a_sorted_plan": "sorted_plan",
    "a2a_row_gather": "row_gather",
    "a2a_row_scatter": "row_scatter",
    "a2a_send_rows_minor": "send_index_rows_minor",
    "a2a_routing_dma": "routing_dma",
    "a2a_plan_kernel": "plan_kernel",
    "a2a_owner_tail": "owner_tail",
    "a2a_fp8_dispatch": "fp8_dispatch",
    "a2a_route_plan": "route_plan_kernel",
    "a2a_sc_dispatch": "sc_dispatch",
    "a2a_fp8_combine": "fp8_combine",
    "a2a_fused_expert_mlp": "fused_expert_mlp",
    "a2a_weight_lookahead": "weight_lookahead",
}


def _exchange(off=()):
    return ds.resolve(RAGGED_ON, list(off), ds.PATHS)


def test_the_exchange_turns_on_its_own_paths_only():
    assert _exchange().paths == EXCHANGE_PATHS
    assert {p.name for p in ds.PATHS if p.parent == ds.EXCHANGE} == EXCHANGE_PATHS
    off = {name: False for name in ds.PARENTS}
    assert not ds.resolve(off, [], ds.PATHS).paths & EXCHANGE_PATHS


@pytest.mark.parametrize(
    "exchange,paths",
    [
        (None, set()),
        (EXCHANGE_ON, EXCHANGE_PATHS),
        ({"skip_padded_tokens": False}, EXCHANGE_PATHS),
    ],
)
def test_get_reads_the_exchange_parent_from_its_section(exchange, paths):
    assert ds.get(_config(exchange=exchange)).paths == paths


@pytest.mark.parametrize("name", ["TPU_MOE_RAGGED_A2A", "TPU_MOE_A2A_SC_DISPATCH"])
def test_get_reads_no_environment(monkeypatch, name):
    """Under Ray DP an engine actor need not see the driver's environment, so
    the exchange's switches come from the config alone."""
    monkeypatch.setenv(name, "1")
    assert ds.get(None).paths == set()
    assert ds.get(_config()).paths == set()


def test_the_sections_off_list_leaves_an_exchange_path_off():
    sw = ds.get(_config({"off": ["a2a_streamed_combine"]}, EXCHANGE_ON))
    assert sw.paths == EXCHANGE_PATHS - {"a2a_streamed_combine"}


def test_the_exchange_section_takes_main_defaults():
    options = ds.exchange_options(_config(exchange=EXCHANGE_ON))
    assert options == ds.MoeExchange(
        skip_padded_tokens=True,
        capacity=-1.0,
        route_capacity=-1.0,
        use_sparse_core=True,
        onehot_permute_threshold=-1,
        owner_output_mode="off",
        dense_expert_threshold=0,
    )
    assert ds.exchange_options(_config()) is None
    assert ds.exchange_options(None) is None


def test_the_exchange_section_reads_every_field():
    raw = dict(
        skip_padded_tokens=False,
        capacity=2.5,
        route_capacity=0.0,
        use_sparse_core=False,
        onehot_permute_threshold=0,
        owner_output_mode="on",
        dense_expert_threshold=8,
    )
    assert ds.exchange_options(_config(exchange=raw)) == ds.MoeExchange(**raw)


@pytest.mark.parametrize(
    "exchange,match",
    [
        ({}, "needs skip_padded_tokens"),
        ({"capacity": 2.0}, "needs skip_padded_tokens"),
        ({"skip_padded_tokens": 1}, "skip_padded_tokens must be a bool"),
        ({**EXCHANGE_ON, "capacity": 2}, "capacity must be a float"),
        ({**EXCHANGE_ON, "capacity": float("inf")}, "capacity must be finite"),
        ({**EXCHANGE_ON, "route_capacity": float("nan")}, "route_capacity must be"),
        ({**EXCHANGE_ON, "owner_output_mode": "ON"}, "owner_output_mode must be"),
        ({**EXCHANGE_ON, "dense_expert_threshold": -1}, "at least 0"),
        ({**EXCHANGE_ON, "skip_padded": True}, r"unknown keys \['skip_padded'\]"),
        (True, "must be a JSON object"),
    ],
)
def test_a_malformed_exchange_section_refuses(exchange, match):
    with pytest.raises(ValueError, match=match):
        ds.exchange_options(_config(exchange=exchange))
    with pytest.raises(ValueError, match=match):
        ds.get(_config(exchange=exchange))


def test_the_router_top_k_is_a_fast_path():
    (router,) = [p for p in ds.PATHS if p.name == "router_softmax_topk"]
    assert router.parent == ds.FAST_PATHS
    assert ds.get(_config({"enabled": True})).path("router_softmax_topk")
    sw = ds.get(_config({"enabled": True, "off": ["router_softmax_topk"]}))
    assert not sw.path("router_softmax_topk")
    assert not ds.get(_config(exchange=EXCHANGE_ON)).path("router_softmax_topk")


def test_the_exchange_switch_sets_every_exchange_keyword():
    kw = ds.exchange_keywords(_exchange(), owner_combine=True)
    assert kw == EXCHANGE_OF_THE_SWITCH


# Paths another path needs (a2a_sorted_plan, a2a_row_scatter) go off only with
# it.
@pytest.mark.parametrize(
    "path", sorted(EXCHANGE_PATHS - {"a2a_sorted_plan", "a2a_row_scatter"})
)
def test_the_off_list_leaves_one_exchange_path_off(path):
    sw = _exchange([path])
    assert sw.paths == EXCHANGE_PATHS - {path}
    expected = dict(EXCHANGE_OF_THE_SWITCH)
    if path in KEYWORD_OF_PATH:
        expected[KEYWORD_OF_PATH[path]] = False
    assert ds.exchange_keywords(sw, owner_combine=True) == expected


@pytest.mark.parametrize("owner_combine", [False, True])
def test_the_streamed_combine_off_reaches_the_op(owner_combine):
    kw = ds.exchange_keywords(
        _exchange(["a2a_streamed_combine"]), owner_combine=owner_combine
    )
    assert kw["streamed_combine"] is False
    assert kw["owner_combine"] is owner_combine


@pytest.mark.parametrize("path", ["a2a_row_gather", "a2a_row_scatter"])
def test_row_copies_refuse_without_the_sorted_plan(path):
    other = {"a2a_row_gather": "a2a_row_scatter", "a2a_row_scatter": "a2a_row_gather"}
    with pytest.raises(ValueError, match=f"{path} needs a2a_sorted_plan"):
        _exchange(["a2a_sorted_plan", other[path]])
    # Leaving the copies (and the send index layout of the row scatter and the
    # plan kernel) off too is fine.
    sw = _exchange(
        [
            "a2a_sorted_plan",
            "a2a_row_gather",
            "a2a_row_scatter",
            "a2a_send_rows_minor",
            "a2a_plan_kernel",
        ]
    )
    assert not sw.path("a2a_sorted_plan")


def test_a_path_that_needs_another_refuses_without_it():
    table = (
        ds.Path("base", OTHER, "a", "owner-a", WHEN),
        ds.Path("needs_base", OTHER, "b", "owner-b", WHEN, needs="base"),
    )
    assert ds.resolve(ON, [], table).paths == {"base", "needs_base"}
    match = r"needs_base needs base: remove base from .*tpu_decode_fast_paths\.off"
    with pytest.raises(ValueError, match=match):
        ds.resolve(ON, ["base"], table)
    assert ds.resolve(ON, ["base", "needs_base"], table).paths == set()


def test_the_send_index_layout_needs_the_row_scatter():
    with pytest.raises(ValueError, match="a2a_send_rows_minor needs a2a_row_scatter"):
        _exchange(["a2a_row_scatter"])
    sw = _exchange(["a2a_row_scatter", "a2a_send_rows_minor"])
    kw = ds.exchange_keywords(sw, owner_combine=True)
    # The sorted plan stays on without the row scatter.
    assert kw == dict(
        EXCHANGE_OF_THE_SWITCH, row_scatter=False, send_index_rows_minor=False
    )
    kw = ds.exchange_keywords(_exchange(["a2a_send_rows_minor"]), owner_combine=True)
    assert kw["row_scatter"] is True and kw["send_index_rows_minor"] is False


def test_the_plan_kernel_needs_the_sorted_plan():
    assert ds.exchange_keywords(_exchange(), owner_combine=True)["plan_kernel"]
    kw = ds.exchange_keywords(_exchange(["a2a_plan_kernel"]), owner_combine=True)
    assert kw["sorted_plan"] is True and kw["plan_kernel"] is False
    off = [
        "a2a_sorted_plan",
        "a2a_row_gather",
        "a2a_row_scatter",
        "a2a_send_rows_minor",
    ]
    with pytest.raises(ValueError, match="a2a_plan_kernel needs a2a_sorted_plan"):
        _exchange(off)
    kw = ds.exchange_keywords(_exchange([*off, "a2a_plan_kernel"]), owner_combine=True)
    assert kw["sorted_plan"] is False and kw["plan_kernel"] is False
    assert kw["row_gather"] is False


def test_the_exchange_keywords_follow_the_layer_not_the_switch():
    plain = ds.exchange_keywords(_exchange(), owner_combine=False)
    assert plain["owner_combine"] is False and plain["owner_tail"] is False
    assert plain["streamed_combine"] is True
    kw = ds.exchange_keywords(_exchange(["a2a_owner_tail"]), owner_combine=True)
    assert kw["owner_combine"] is True and kw["owner_tail"] is False


def test_without_the_owner_combine_path_the_streamed_combine_serves_the_layer():
    sw = _exchange(["a2a_owner_combine"])
    assert not sw.path("a2a_owner_combine")
    # The tail is on as a path but acts only on a layer with the owner combine.
    assert sw.path("a2a_owner_tail")
    assert not ds.owner_combine_layer(sw, _facts())
    kw = ds.exchange_keywords(sw, owner_combine=False)
    assert kw["owner_combine"] is False and kw["owner_tail"] is False
    assert kw["streamed_combine"] is True


# The owner combine of a layer.


def _facts(**overrides):
    base = dict(
        sequence_parallel=False,
        pcp_size=1,
        skip_final_all_reduce=False,
        has_output_transform=False,
        scaling_factor=1.0,
        zero_expert_router=False,
    )
    return ds.OwnerCombineFacts(**{**base, **overrides})


@pytest.mark.parametrize(
    "overrides,armed",
    [
        ({}, True),
        ({"sequence_parallel": True}, False),
        ({"pcp_size": 2}, False),
        ({"skip_final_all_reduce": True}, False),
        ({"has_output_transform": True}, False),
        ({"scaling_factor": 2.5}, False),
        ({"zero_expert_router": True}, False),
    ],
)
def test_the_owner_combine_of_a_layer_follows_the_runner_facts(overrides, armed):
    assert ds.owner_combine_layer(_exchange(), _facts(**overrides)) is armed


def test_the_owner_combine_of_a_layer_needs_the_switches_and_the_facts():
    assert not ds.owner_combine_layer(_exchange(), None)
    assert not ds.owner_combine_layer(_exchange(["a2a_owner_combine"]), _facts())
    off = {name: False for name in ds.PARENTS}
    assert not ds.owner_combine_layer(ds.resolve(off, [], ds.PATHS), _facts())


@pytest.mark.parametrize("scaling", [1.0, 2.5])
def test_the_op_and_the_runner_read_one_decision(scaling):
    """The op takes ``owner_combine`` and the runner arms its post-processing
    from the same attribute, so a layer the runner cannot arm is not summed
    over TP by the op as well."""

    class Layer:
        pass

    layer = Layer()
    setattr(layer, ds.OWNER_FACTS_ATTR, lambda: _facts(scaling_factor=scaling))
    armed = ds.arm_owner_combine(layer, _exchange())
    assert armed is (scaling == 1.0)
    op = ds.exchange_keywords(_exchange(), owner_combine=armed)
    assert op["owner_combine"] is getattr(layer, ds.OWNER_COMBINE_ATTR) is armed
    assert op["owner_tail"] is armed


def test_a_layer_without_runner_facts_arms_no_owner_combine():
    """A layer whose runner gave no ``OWNER_FACTS_ATTR`` is decided and
    stored as not summed over TP, so the op and the runner agree on it."""

    class Layer:
        pass

    layer = Layer()
    assert ds.arm_owner_combine(layer, _exchange()) is False
    assert getattr(layer, ds.OWNER_COMBINE_ATTR) is False


def test_the_sections_are_part_of_the_compile_cache_key():
    """The decode paths and the exchange's settings pick which kernel
    variants are traced and how large the exchange's buffers are, so neither
    section is one of the diagnostics-only keys the compile factors leave
    out."""
    from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert ds.SECTION not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert ds.EXCHANGE not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
