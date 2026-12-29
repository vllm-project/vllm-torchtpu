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
"""Unit tests for scripts/vllm/benchmarking/agentx_points.py."""

import importlib.util
import json
import pathlib
import sys

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "agentx_points.py"
)
_existing = sys.modules.get("agentx_points")
if (
    _existing is not None
    and getattr(_existing, "__file__", None) is not None
    and pathlib.Path(_existing.__file__).resolve() == _SCRIPT.resolve()
):
    agentx_points = _existing
else:
    _spec = importlib.util.spec_from_file_location("agentx_points", _SCRIPT)
    assert _spec is not None and _spec.loader is not None
    agentx_points = importlib.util.module_from_spec(_spec)
    sys.modules["agentx_points"] = agentx_points
    _spec.loader.exec_module(agentx_points)


def _write_export(
    root: pathlib.Path,
    rel: str,
    payload: dict | None = None,
) -> pathlib.Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload or {"request_count": {"avg": 10.0}}))
    return path


def test_pairs_top_level_aggregate_export_and_hard_timeout_on_same_scope(tmp_path):
    agg = tmp_path / "agentx_k3_c8.json"
    agg.write_text("{}")
    exp = _write_export(tmp_path, "conc_8/aiperf_artifacts/profile_export_aiperf.json")
    (tmp_path / "conc_8" / "HARD_TIMEOUT").write_text("")

    points = agentx_points.discover_agentx_points(tmp_path)

    assert points == [
        agentx_points.DiscoveredAgentxPoint(
            key="agentx_k3_c8",
            concurrency=8,
            parent_dir=tmp_path.resolve(),
            aggregate_path=agg,
            export_path=exp,
            hard_timeout=True,
        )
    ]
    assert not hasattr(points[0], "preferred_path")


def test_aggregate_discovery_is_top_level_only_and_ignores_non_agentx_files(tmp_path):
    good = tmp_path / "agentx_k3_c4.json"
    good.write_text("{}")
    # Speed-grid cells, lm_eval results, c0/c01, and nested aggregates are ignored.
    (tmp_path / "isl1024_osl1024_c64.json").write_text("{}")
    (tmp_path / "results_gsm8k_c8.json").write_text("{}")
    (tmp_path / "agentx_c0.json").write_text("{}")
    (tmp_path / "agentx_c01.json").write_text("{}")
    nested = tmp_path / "nested" / "agentx_c8.json"
    nested.parent.mkdir()
    nested.write_text("{}")

    points = agentx_points.discover_agentx_points(tmp_path)

    assert points == [
        agentx_points.DiscoveredAgentxPoint(
            key="agentx_k3_c4",
            concurrency=4,
            parent_dir=tmp_path.resolve(),
            aggregate_path=good,
        )
    ]


def test_nested_conc_directories_resolve_to_innermost_conc_scope(tmp_path):
    outer = _write_export(
        tmp_path, "conc_8/aiperf_artifacts/profile_export_aiperf.json"
    )
    nested = _write_export(tmp_path, "conc_8/inner/conc_16/profile_export_aiperf.json")

    points = agentx_points.discover_agentx_points(tmp_path)

    assert points == [
        agentx_points.DiscoveredAgentxPoint(
            key="c8",
            concurrency=8,
            parent_dir=tmp_path.resolve(),
            export_path=outer,
        ),
        agentx_points.DiscoveredAgentxPoint(
            key="conc_8/inner/c16",
            concurrency=16,
            parent_dir=(tmp_path / "conc_8" / "inner").resolve(),
            export_path=nested,
        ),
    ]


def test_per_directory_scoping_prevents_cross_subtree_timeout_bleed(tmp_path):
    exp_a = _write_export(
        tmp_path, "run_a/conc_16/aiperf_artifacts/profile_export_aiperf.json"
    )
    (tmp_path / "run_a" / "conc_16" / "HARD_TIMEOUT").write_text("")
    exp_b = _write_export(
        tmp_path, "run_b/conc_16/aiperf_artifacts/profile_export_aiperf.json"
    )
    top_agg = tmp_path / "top_c16.json"
    top_agg.write_text("{}")

    by_key = {p.key: p for p in agentx_points.discover_agentx_points(tmp_path)}

    assert by_key == {
        "run_a/c16": agentx_points.DiscoveredAgentxPoint(
            key="run_a/c16",
            concurrency=16,
            parent_dir=(tmp_path / "run_a").resolve(),
            export_path=exp_a,
            hard_timeout=True,
        ),
        "run_b/c16": agentx_points.DiscoveredAgentxPoint(
            key="run_b/c16",
            concurrency=16,
            parent_dir=(tmp_path / "run_b").resolve(),
            export_path=exp_b,
            hard_timeout=False,
        ),
        "top_c16": agentx_points.DiscoveredAgentxPoint(
            key="top_c16",
            concurrency=16,
            parent_dir=tmp_path.resolve(),
            aggregate_path=top_agg,
            hard_timeout=False,
        ),
    }


@pytest.mark.parametrize(
    "raw_bytes",
    [
        json.dumps(
            {"input_config": {"phases": [{"kind": "profiling", "concurrency": 16}]}}
        ).encode("utf-8"),
        b'{"request_count": {"av',
        b'{"request_count": "\xc3',
    ],
)
def test_top_level_export_is_always_skipped_outside_conc_dir(
    tmp_path, capsys, raw_bytes
):
    stray = tmp_path / "profile_export_aiperf.json"
    stray.write_bytes(raw_bytes)
    (tmp_path / "conc_16").mkdir()
    (tmp_path / "conc_16" / "HARD_TIMEOUT").write_text("")

    points = agentx_points.discover_agentx_points(tmp_path)

    assert points == [
        agentx_points.DiscoveredAgentxPoint(
            key="c16",
            concurrency=16,
            parent_dir=tmp_path.resolve(),
            export_path=None,
            hard_timeout=True,
        )
    ]
    assert capsys.readouterr().err == (
        f"Skipping {stray}: not under a conc_<N>/ directory, so not an AgentX point.\n"
    )


def test_standalone_and_ancestor_hard_timeout_markers(tmp_path):
    standalone_dir = tmp_path / "standalone"
    (standalone_dir / "conc_16").mkdir(parents=True)
    (standalone_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    assert agentx_points.discover_agentx_points(standalone_dir) == [
        agentx_points.DiscoveredAgentxPoint(
            key="c16",
            concurrency=16,
            parent_dir=standalone_dir.resolve(),
            hard_timeout=True,
        )
    ]

    ancestor_dir = tmp_path / "ancestor"
    ancestor_dir.mkdir()
    (ancestor_dir / "HARD_TIMEOUT").write_text("")
    agg = ancestor_dir / "agentx_c8.json"
    agg.write_text("{}")
    assert agentx_points.discover_agentx_points(ancestor_dir) == [
        agentx_points.DiscoveredAgentxPoint(
            key="agentx_c8",
            concurrency=8,
            parent_dir=ancestor_dir.resolve(),
            aggregate_path=agg,
            hard_timeout=True,
        )
    ]


def test_symlink_escaping_results_dir_does_not_inherit_outside_timeout(tmp_path):
    outside = tmp_path / "outside"
    outside_sub = outside / "sub"
    outside_sub.mkdir(parents=True)
    (outside / "HARD_TIMEOUT").write_text("")
    (outside_sub / "profile_export_aiperf.json").write_text("{}")
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    (sym_root / "link").symlink_to(outside_sub)

    assert not agentx_points.has_hard_timeout_ancestor(
        sym_root, sym_root / "link" / "profile_export_aiperf.json"
    )
    assert (
        agentx_points.conc_dir_scope(
            sym_root, sym_root / "link" / "profile_export_aiperf.json"
        )
        is None
    )


def test_duplicate_exports_or_aggregates_in_same_scope_raise(tmp_path):
    dup_exports = tmp_path / "dup_exports"
    first = _write_export(
        dup_exports, "conc_16/aiperf_artifacts/profile_export_aiperf.json"
    )
    second = _write_export(dup_exports, "conc_16/rerun/profile_export_aiperf.json")
    with pytest.raises(
        ValueError,
        match=f"duplicate AgentX concurrency point 'c16': {first} and {second}",
    ):
        agentx_points.discover_agentx_points(dup_exports)

    dup_aggs = tmp_path / "dup_aggs"
    dup_aggs.mkdir()
    agg_a = dup_aggs / "a_c8.json"
    agg_b = dup_aggs / "b_c8.json"
    agg_a.write_text("{}")
    agg_b.write_text("{}")
    with pytest.raises(
        ValueError,
        match=f"duplicate AgentX aggregate for point 'c8': {agg_a} and {agg_b}",
    ):
        agentx_points.discover_agentx_points(dup_aggs)


@pytest.mark.parametrize(
    "stray_rel",
    [
        "profile_export_aiperf.json",
        "wrong_location/profile_export_aiperf.json",
        "conc_abc/profile_export_aiperf.json",
        "conc_0/aiperf_artifacts/profile_export_aiperf.json",
        "conc_016/aiperf_artifacts/profile_export_aiperf.json",
    ],
)
def test_exports_outside_conc_dir_are_skipped(tmp_path, capsys, stray_rel):
    stray = _write_export(tmp_path, stray_rel)

    assert agentx_points.discover_agentx_points(tmp_path) == []
    assert capsys.readouterr().err == (
        f"Skipping {stray}: not under a conc_<N>/ directory, so not an AgentX point.\n"
    )


def test_discover_agentx_points_include_conc_dirs(tmp_path):
    (tmp_path / "conc_16").mkdir()
    (tmp_path / "conc_16" / "replay.log").write_text("stopped early\n")
    (tmp_path / "conc_0").mkdir()
    (tmp_path / "conc_016").mkdir()
    (tmp_path / "conc_abc").mkdir()
    (tmp_path / "conc_8").write_text("not a dir")

    assert agentx_points.discover_agentx_points(tmp_path) == []
    assert agentx_points.discover_agentx_points(tmp_path, include_conc_dirs=True) == [
        agentx_points.DiscoveredAgentxPoint(
            key="c16",
            concurrency=16,
            parent_dir=tmp_path.resolve(),
        )
    ]

    # Ancestor HARD_TIMEOUT applies to a resultless conc_<N>/ directory too.
    (tmp_path / "HARD_TIMEOUT").write_text("")
    assert agentx_points.discover_agentx_points(tmp_path, include_conc_dirs=True) == [
        agentx_points.DiscoveredAgentxPoint(
            key="c16",
            concurrency=16,
            parent_dir=tmp_path.resolve(),
            hard_timeout=True,
        )
    ]


def test_dotted_get_and_aggregate_paths():
    payload = {
        "request_metrics": {
            "throughput": {"output": {"tokens_per_second": 352}},
            "latency": {"intvty": {"p90": 40.5}},
        },
        "bad": {"bool": True, "nan": float("nan"), "inf": float("inf")},
    }
    assert (
        agentx_points.dotted_get(payload, agentx_points.AGGREGATE_OUTPUT_TPUT_PATH)
        == 352.0
    )
    assert (
        agentx_points.dotted_get(payload, agentx_points.AGGREGATE_P90_INTVTY_PATH)
        == 40.5
    )
    assert agentx_points.dotted_get(payload, "bad.bool") is None
    assert agentx_points.dotted_get(payload, "bad.nan") is None
    assert agentx_points.dotted_get(payload, "bad.inf") is None
    assert agentx_points.dotted_get(payload, "bad.missing") is None
    assert agentx_points.dotted_get({"a": 1}, "a.b") is None
