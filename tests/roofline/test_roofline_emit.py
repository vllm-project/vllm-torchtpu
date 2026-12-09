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
"""CPU unit tests for physics-only ceiling curve export and solve JSON payloads."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import pytest

import vllm_torchtpu.roofline as rf_pkg
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    make_scenario,
    run_cli_json,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    CeilingRow,
    ParetoPoint,
    SolveOptions,
    TrafficScenario,
    build_solve_payload,
    cli,
    emit_ceiling_rows,
    format_parallelism,
    format_solve_json,
    format_submodule_parallelism,
    pool_label,
    solve_serving_plan,
    top_layout_roles,
    top_layouts,
)
from vllm_torchtpu.roofline.constants import (
    CHIP_SPEC_SCHEMA,
    DEFAULT_TOP_K,
    NO_FEASIBLE_LAYOUT_WARNING,
    SLO_VERDICT_RULED_OUT,
    SOLVE_SCHEMA,
    UNKNOWN_THINK_TIME_WARNING,
)
from vllm_torchtpu.roofline.schema import _point_struct_key, _pool_key
from vllm_torchtpu.roofline.solver import _merge_floor_times_min

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_CEILING_KEYS: tuple[str, ...] = (
    "est_interactivity_tok_s",
    "token_throughput_per_chip",
    "output_throughput_per_chip",
    "output_throughput_per_slice",
    "request_rate_qps",
    "est_ttft_ms",
    "est_tpot_ms",
    "concurrency",
    "total_chips",
    "decode_instances",
    "prefill_instances",
    "mode",
    "binding_unit",
    "slo_met",
    "is_pareto",
    "decode_topology",
    "decode_parallelism",
    "prefill_topology",
    "prefill_parallelism",
)
_USAGE_EXIT_CODE: int = 2
_MIN_ENTRIES_FOR_OPPOSITE_ROLE: int = 2
_TOP_K_THREE: int = 3
_BUDGET_EIGHT_CHIPS: int = 8
_BUDGET_SIXTEEN_CHIPS: int = 16
_ASYM_PREFILL_INSTANCES: int = 2
_NUM_CHIPS_FOUR: int = 4
_MAX_INSTANCES_TWO: int = 2
_DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 16)
_SORT_SCENARIO_ISL: int = 4096
_SORT_SCENARIO_OSL: int = 256
_PINNED_ISL: int = 1024
_PINNED_OSL: int = 128
_PINNED_TPOT_SLO_MS: float = 25.0
_TP_EIGHT: int = 8
_EP_FOUR: int = 4
_TP_FOUR: int = 4
_PP_TWO: int = 2
_POOL_TWO_INSTANCES: int = 2
_TOP_K_PREFIX_LIMITS: tuple[int, ...] = (1, 2, 3, 5, 10)
_RESIDUAL_PREFIX_HIT_RATE: float = 0.9
_RESIDUAL_CONCURRENCIES: tuple[int, ...] = (1, 8, 64)
_RESIDUAL_DISAGG_CHIPS: int = 16
_RESIDUAL_DISAGG_CONCURRENCIES: tuple[int, ...] = (8, 32)


def _write_single_slice_chip_spec(path: Path) -> Path:
    """Write a minimal single-2x2x1-slice chip spec for bounded CLI disagg tests."""
    path.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "tpu7x_single_slice",
                "base": "tpu7x",
                "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_solve_and_ceiling_output_have_no_launch_commands(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve/ceiling emit pure JSON, no launch args, and stderr HF diffs."""
    assert CeilingRow is rf_pkg.CeilingRow
    assert tuple(CeilingRow.__annotations__) == _CEILING_KEYS

    with pytest.raises(SystemExit) as emit_exc:
        cli.main(["emit", "--help"])
    assert emit_exc.value.code != 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as help_exc:
        cli.main(["--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "ceiling" in help_text
    assert "solve" in help_text

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    solve_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "8",
        ],
    )
    assert isinstance(solve_payload, dict)
    assert "vllm serve" not in json.dumps(solve_payload)
    assert "commands" not in solve_payload
    assert "cli_args" not in solve_payload
    assert "prefill_cli_args" not in solve_payload

    ceiling_argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "auto",
        "--max-chips",
        "8",
        "--concurrency",
        "8",
    ]
    assert cli.main([*ceiling_argv, "--json"]) == 0
    json_cap = capsys.readouterr()
    assert "vllm serve" not in json_cap.out
    assert "# HF config diffs" not in json_cap.out
    assert "WARNING:" not in json_cap.out
    assert "# HF config diffs:" in json_cap.err
    assert "kv_dtype" in json_cap.err
    assert "state_dtype" in json_cap.err
    assert "WARNING:" not in json_cap.err
    json_rows = json.loads(json_cap.out)
    assert json_rows
    assert tuple(json_rows[0]) == _CEILING_KEYS

    assert cli.main(ceiling_argv) == 0
    jsonl_cap = capsys.readouterr()
    assert "# HF config diffs:" in jsonl_cap.err
    jsonl_rows = [
        json.loads(line) for line in jsonl_cap.out.splitlines() if line.strip()
    ]
    assert jsonl_rows == json_rows

    assert (
        cli.main(
            [
                *ceiling_argv,
                "--kv-dtype",
                "bf16",
                "--state-dtype",
                "fp32",
                "--json",
            ]
        )
        == 0
    )
    restored_cap = capsys.readouterr()
    assert "# HF config diffs" not in restored_cap.err
    assert json.loads(restored_cap.out)


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
@pytest.mark.parametrize("mode", ["mixed", "disagg", "auto"])
def test_emit_ceiling_rows_covers_every_candidate(
    fixture_name: str,
    mode: Literal["mixed", "disagg", "auto"],
) -> None:
    """Verify emit_ceiling_rows preserves every candidate across fixtures and modes."""
    bundle = load_locked_bundle(fixture_name)
    scenario = make_scenario(
        "chat-8k1k",
        prefix_hit_rate=0.5,
        concurrencies=(1, 8),
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        scenario,
        SolveOptions(
            mode=mode,
            max_chips=8,
            include_pairs=mode in ("disagg", "auto"),
        ),
    )
    rows: list[CeilingRow] = emit_ceiling_rows(serving_plan)
    assert len(rows) == len(serving_plan.candidates)
    assert rows
    assert tuple(rows[0]) == _CEILING_KEYS
    assert any(row["is_pareto"] for row in rows)
    for row in rows:
        assert row["output_throughput_per_slice"] == pytest.approx(
            row["request_rate_qps"] * scenario.osl
        )
        assert row["output_throughput_per_chip"] == pytest.approx(
            row["output_throughput_per_slice"] / row["total_chips"]
        )


def test_ceiling_cli_infeasible_slo_and_pool_only(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify infeasible SLO exports slo_met=False rows and pool-only yields []."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc_ceil = cli.main(
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "16",
            "--tpot-slo-ms",
            "0.001",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc_ceil == 0
    rows = json.loads(captured.out)
    assert len(rows) >= 1
    assert all(not row["slo_met"] for row in rows)
    assert "WARNING:" in captured.err
    assert "# HF config diffs:" in captured.err

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    pool_only_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        make_scenario("disagg-pool-only", tpot_slo_ms=0.001),
        SolveOptions(
            mode="disagg",
            max_chips=8,
            include_pairs=False,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    assert emit_ceiling_rows(pool_only_plan) == []
    assert any("DISAGG_PAIRS_NOT_EVALUATED" in warn for warn in pool_only_plan.warnings)


@pytest.mark.parametrize(
    ("extra_flags", "expected_warning"),
    [
        (
            ["--mode", "mixed", "--max-chips", "4", "--hbm-reserve-gb", "102.9"],
            f"WARNING: {NO_FEASIBLE_LAYOUT_WARNING}",
        ),
        (
            ["--mode", "disagg", "--max-chips", "4"],
            "WARNING:",
        ),
        (
            [
                "--chip-spec",
                "{chip_spec}",
                "--mode",
                "disagg",
                "--pairs",
                "--max-instances",
                "2",
                "--hbm-reserve-gb",
                "191.9",
            ],
            f"WARNING: {NO_FEASIBLE_LAYOUT_WARNING}",
        ),
    ],
    ids=[
        "mixed_hbm_blocked",
        "disagg_4chips_no_pair",
        "disagg_pairs_max_instances_hbm_blocked",
    ],
)
def test_ceiling_cli_warns_and_exits_nonzero_when_no_layout_fits(
    extra_flags: list[str],
    expected_warning: str,
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Write warning to stderr and exit 1 with empty JSON list when nothing fits."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    resolved_flags = [flag.format(chip_spec=spec_path) for flag in extra_flags]
    argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--concurrency",
        "8",
        *resolved_flags,
        "--json",
    ]
    exit_code = cli.main(argv)
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out.strip() == "[]"
    assert expected_warning in captured.err
    assert "# HF config diffs:" in captured.err


@pytest.mark.parametrize("mode", ["auto", "mixed"])
def test_ceiling_cli_max_instances_validation(
    mode: Literal["auto", "mixed"],
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce --max-chips or pins when --max-instances is used without --pairs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "ceiling",
                "--config",
                str(cfg_path),
                "--chip-spec",
                str(spec_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                mode,
                "--max-instances",
                "1",
                "--concurrency",
                "8",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    err = capsys.readouterr().err
    assert "--max-chips or complete pins" in err
    assert "--mode disagg --pairs with --max-instances" in err


def test_ceiling_cli_disagg_pairs_allows_max_instances(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Allow ceiling --mode disagg --pairs with --max-instances without --max-chips."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "ceiling",
                "--config",
                str(cfg_path),
                "--chip-spec",
                str(spec_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "disagg",
                "--pairs",
                "--max-instances",
                "1",
                "--concurrency",
                "8",
                "--json",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    assert "--max-instances must be >= 2" in capsys.readouterr().err

    rows = run_cli_json(
        capsys,
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            "2",
            "--concurrency",
            "8",
        ],
    )
    assert isinstance(rows, list)
    assert rows
    assert tuple(rows[0]) == _CEILING_KEYS
    assert all(row["mode"] == "disagg" for row in rows)


def test_ceiling_cli_top_k_and_sort_by_bounds_rows(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --top-k bounds rows per concurrency and --sort-by changes ranking."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    top_k_limit = 2
    concurrencies = (1, 8)
    base_argv = [
        "ceiling",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "auto",
        "--max-chips",
        "8",
        "--concurrency",
        "1,8",
    ]
    unbounded_rows = run_cli_json(capsys, [*base_argv, "--sort-by", "throughput"])
    tput_rows = run_cli_json(
        capsys,
        [*base_argv, "--sort-by", "throughput", "--top-k", str(top_k_limit)],
    )
    inter_rows = run_cli_json(
        capsys,
        [*base_argv, "--sort-by", "interactivity", "--top-k", str(top_k_limit)],
    )
    assert isinstance(unbounded_rows, list)
    assert isinstance(tput_rows, list)
    assert isinstance(inter_rows, list)
    assert len(tput_rows) == top_k_limit * len(concurrencies)
    assert len(inter_rows) == top_k_limit * len(concurrencies)

    for conc in concurrencies:
        unbounded_group = [row for row in unbounded_rows if row["concurrency"] == conc]
        tput_group = [row for row in tput_rows if row["concurrency"] == conc]
        inter_group = [row for row in inter_rows if row["concurrency"] == conc]
        assert len(unbounded_group) > top_k_limit
        assert len(tput_group) == top_k_limit
        assert len(inter_group) == top_k_limit
        assert tput_group == unbounded_group[:top_k_limit]
        assert tuple(tput_group[0]) == _CEILING_KEYS
        assert tuple(inter_group[0]) == _CEILING_KEYS
        assert (
            tput_group[0]["output_throughput_per_chip"]
            >= tput_group[1]["output_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            >= inter_group[1]["est_interactivity_tok_s"]
        )
        assert (
            tput_group[0]["output_throughput_per_chip"]
            > inter_group[0]["output_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            > tput_group[0]["est_interactivity_tok_s"]
        )


def test_solve_default_returns_all_layouts_ordered_per_concurrency(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve --json returns all legal layouts ordered per concurrency."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "auto",
            "--max-chips",
            str(_NUM_CHIPS_FOUR),
            "--concurrency",
            "1,16",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == SOLVE_SCHEMA
    assert payload["top_k_limit"] is None
    assert payload["sort_by"] == "throughput"
    assert payload["prefill_pools"]
    assert payload["decode_pools"]
    assert payload["provenance"]["calibrated"] is False
    assert "p90" not in payload["provenance"]["basis"].lower()
    assert payload["model"] == str(cfg_path)
    for concurrency in _DEFAULT_CONCURRENCIES:
        cands = [p for p in payload["candidates"] if p["concurrency"] == concurrency]
        assert len(cands) > DEFAULT_TOP_K
        assert any(p["is_pareto"] for p in cands)
        tputs = [p["output_throughput_per_chip"] for p in cands]
        assert tputs == sorted(tputs, reverse=True)
    for entry in payload["top_k"]:
        assert "launch" not in entry


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("sort_by", ["throughput", "interactivity"])
def test_sort_by_roles_margins_floor_bounds_and_residual(
    fixture_name: str,
    sort_by: Literal["throughput", "interactivity"],
) -> None:
    """Verify sort_by roles/margins, FloorTimes 4-bound max, and residual payload."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="sort-roles-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=_DEFAULT_CONCURRENCIES,
        kv_working_set_turns=1.0,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR, sort_by=sort_by),
    )
    payload = build_solve_payload(
        serving_plan, chip=chip, dtypes=bundle.dtypes, top_k=_TOP_K_THREE
    )
    assert format_solve_json(payload)
    assert payload["sort_by"] == sort_by
    assert "p90" not in payload["provenance"]["basis"].lower()
    top_entries = payload["top_k"]
    assert top_entries
    expected_rank1_role = (
        "max_interactivity" if sort_by == "interactivity" else "max_throughput"
    )
    assert top_entries[0]["frontier_role"] == expected_rank1_role
    assert top_entries[0]["margin_vs_rank1_pct"] == 0.0
    for entry in top_entries[1:]:
        assert entry["margin_vs_rank1_pct"] <= 0.0
    full_entries = build_solve_payload(
        serving_plan, chip=chip, dtypes=bundle.dtypes, top_k=None
    )["top_k"]
    assert top_entries[0]["frontier_role"] == full_entries[0]["frontier_role"]
    if len(full_entries) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE:
        expected_opp_role = (
            "max_throughput" if sort_by == "interactivity" else "max_interactivity"
        )
        opp_metric_key = (
            "output_throughput_per_chip"
            if sort_by == "interactivity"
            else "est_interactivity_tok_s"
        )
        best_full_opp = max(
            full_entries, key=lambda entry: entry["point"][opp_metric_key]
        )
        opp_entries = [
            entry
            for entry in full_entries
            if entry["frontier_role"] == expected_opp_role
        ]
        if best_full_opp is full_entries[0] and full_entries[0]["frontier_role"] in (
            expected_rank1_role,
            f"{expected_rank1_role}+{expected_opp_role}",
        ):
            assert not opp_entries
        else:
            assert len(opp_entries) == 1
            assert opp_entries[0]["point"][opp_metric_key] == pytest.approx(
                best_full_opp["point"][opp_metric_key], rel=1e-9
            )
    for point in serving_plan.candidates:
        assert point.decode_floor is not None
        assert point.decode_pool.residual in ("replicated", "sp")
        max_bound = max(
            point.decode_floor.hbm_bound_ms,
            point.decode_floor.matmul_bound_ms,
            point.decode_floor.vector_bound_ms,
            point.decode_floor.coll_bound_ms,
        )
        assert max_bound == pytest.approx(point.decode_floor.hard_floor_ms, rel=1e-9)


@pytest.mark.parametrize("top_k", [None, 1, _TOP_K_THREE])
def test_top_k_preserves_frontier_and_single_host_fit_while_slicing_payload(
    top_k: int | None,
) -> None:
    """Verify top_k slices payload lists per concurrency without truncating plan."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="top-k-presentation-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=_DEFAULT_CONCURRENCIES,
        kv_working_set_turns=1.0,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="auto", max_chips=_BUDGET_EIGHT_CHIPS),
    )
    full_payload = build_solve_payload(serving_plan, chip=chip, top_k=None)
    k_payload = build_solve_payload(serving_plan, chip=chip, top_k=top_k)
    assert (
        k_payload["single_host_fit"]["status"]
        == full_payload["single_host_fit"]["status"]
    )
    assert len(k_payload["frontier"]) == len(full_payload["frontier"])
    if top_k is not None:
        assert len(k_payload["top_k"]) <= top_k
        for concurrency in _DEFAULT_CONCURRENCIES:
            cands = [
                p for p in k_payload["candidates"] if p["concurrency"] == concurrency
            ]
            pref = [
                r for r in k_payload["prefill_pools"] if r["concurrency"] == concurrency
            ]
            dec = [
                r for r in k_payload["decode_pools"] if r["concurrency"] == concurrency
            ]
            assert len(cands) == top_k
            assert len(pref) == top_k
            assert len(dec) == top_k


def test_solve_cli_pins_symmetric_and_asymmetric_budgets(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify symmetric and asymmetric topology/P:D pins derive budget and pools."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    sym_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--isl",
            str(_PINNED_ISL),
            "--osl",
            str(_PINNED_OSL),
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "4",
            "--mode",
            "disagg",
            "--prefill-topology",
            "2x2x1",
            "--decode-topology",
            "2x2x1",
            "--pd",
            "1:1",
        ],
    )
    assert isinstance(sym_payload, dict)
    assert sym_payload["budget"] == _BUDGET_EIGHT_CHIPS
    assert sym_payload["budget_source"] == "pins"
    assert sym_payload["pins"] == {
        "prefill_topology": "2x2x1",
        "decode_topology": "2x2x1",
        "pd_ratio": "1:1",
    }
    assert sym_payload["scenario"]["think_time_s"] is None
    assert sym_payload["candidates"]
    assert all(
        point["total_chips"] == _BUDGET_EIGHT_CHIPS
        for point in sym_payload["candidates"]
    )

    asym_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--isl",
            str(_PINNED_ISL),
            "--osl",
            str(_PINNED_OSL),
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "4",
            "--mode",
            "disagg",
            "--prefill-topology",
            "2x2x1",
            "--decode-topology",
            "2x2x2",
            "--pd",
            "2:1",
        ],
    )
    assert isinstance(asym_payload, dict)
    assert asym_payload["budget"] == _BUDGET_SIXTEEN_CHIPS
    assert asym_payload["budget_source"] == "pins"
    assert asym_payload["candidates"]
    for point in asym_payload["candidates"]:
        assert point["prefill_pool"]["instances"] == _ASYM_PREFILL_INSTANCES
        assert point["prefill_pool"]["topology"] == "2x2x1"
        assert point["decode_pool"]["instances"] == 1
        assert point["decode_pool"]["topology"] == "2x2x2"
        assert point["total_chips"] == _BUDGET_SIXTEEN_CHIPS


def test_solve_max_instances_budget_and_cli_guard(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify max_instances library budget, CLI mixed rejection, and disagg pair."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    lib_scen = TrafficScenario(
        name="lib-max-inst",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(_NUM_CHIPS_FOUR,),
        kv_working_set_turns=1.0,
    )
    lib_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        lib_scen,
        SolveOptions(mode="mixed", max_instances=_MAX_INSTANCES_TWO),
    )
    assert lib_plan.budget_source == "max_instances"
    lib_payload = build_solve_payload(lib_plan, chip=CHIPS["tpu7x"])
    assert lib_payload["budget_source"] == "max_instances"
    assert lib_payload["chip_budget"]["max_chips"] is None

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1_solve.json")
    for mode in ("mixed", "auto", "disagg"):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "solve",
                    "--config",
                    str(cfg_path),
                    "--chip-spec",
                    str(spec_path),
                    "--example-scenario",
                    "chat-8k1k",
                    "--mode",
                    mode,
                    "--max-instances",
                    "1",
                    "--concurrency",
                    "4",
                    "--json",
                ]
            )
        assert exc_info.value.code == _USAGE_EXIT_CODE
        err = capsys.readouterr().err
        assert "--max-chips or complete pins" in err
        assert "--mode disagg --pairs with --max-instances" in err

    disagg_inst_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            str(_MAX_INSTANCES_TWO),
            "--concurrency",
            "4",
        ],
    )
    assert isinstance(disagg_inst_payload, dict)
    assert disagg_inst_payload["budget_source"] == "max_instances"
    assert disagg_inst_payload["chip_budget"]["max_chips"] is None
    assert disagg_inst_payload["candidates"]


def test_solve_validation_rejects_invalid_pins_and_warns_unknown_think_time() -> None:
    """Verify invalid pin failures and UNKNOWN_THINK_TIME_WARNING on omitted pause."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_scen = TrafficScenario(
        name="pin-err",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(_NUM_CHIPS_FOUR,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=_PINNED_TPOT_SLO_MS,
    )
    with pytest.raises(ValueError, match="Unknown decode_topology"):
        solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            CHIPS["tpu7x"],
            base_scen,
            SolveOptions(
                mode="mixed",
                max_chips=_NUM_CHIPS_FOUR,
                decode_topology="9x9x9",
            ),
        )
    with pytest.raises(ValueError, match="mode='mixed'"):
        solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            CHIPS["tpu7x"],
            base_scen,
            SolveOptions(
                mode="mixed",
                max_chips=_BUDGET_EIGHT_CHIPS,
                pd_ratio=(1, 1),
            ),
        )
    single_slo_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        base_scen,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR),
    )
    assert UNKNOWN_THINK_TIME_WARNING in single_slo_plan.warnings

    osl_one_tpot_only = TrafficScenario(
        name="osl1-tpot-only-no-think",
        isl=_PINNED_ISL,
        osl=1,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=None,
        tpot_slo_ms=10.0,
    )
    osl_one_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        osl_one_tpot_only,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR),
    )
    assert UNKNOWN_THINK_TIME_WARNING not in osl_one_plan.warnings


@pytest.mark.parametrize(
    ("pool", "moe_kind", "expected"),
    [
        (
            {"tp": _TP_EIGHT, "ep": _EP_FOUR, "dp": 1, "pp": 1, "pcp": 1},
            "moe",
            "Attn: TP8 · MoE: EP4 x TP2",
        ),
        (
            {"tp": _TP_EIGHT, "ep": _TP_EIGHT, "dp": 1, "pp": 1, "pcp": 1},
            "moe",
            "Attn: TP8 · MoE: EP8",
        ),
        (
            {"tp": _TP_FOUR, "ep": 1, "dp": _PP_TWO, "pp": _PP_TWO, "pcp": 1},
            "moe",
            "PP2 · Attn: TP4 x DP2 · MoE: TP4",
        ),
        (
            {"tp": _TP_FOUR, "ep": 1, "dp": _PP_TWO, "pp": 1, "pcp": 1},
            "dense",
            "TP4 x DP2",
        ),
    ],
    ids=["moe_subgroup", "moe_full_ep", "pp_moe_tp", "dense_no_moe"],
)
def test_format_submodule_parallelism(
    pool: dict[str, int],
    moe_kind: Literal["moe", "dense"],
    expected: str,
) -> None:
    """Verify format_submodule_parallelism renders EP x TP, PP, and dense layouts."""
    assert format_submodule_parallelism(pool, has_moe=moe_kind == "moe") == expected


@pytest.mark.parametrize(
    ("pool", "expected_par", "expected_label"),
    [
        (
            {
                "topology": "2x2x1",
                "instances": 1,
                "tp": _TP_EIGHT,
                "dp": 1,
                "ep": _TP_EIGHT,
                "pp": 1,
                "pcp": 1,
                "kv_split": 1,
            },
            "TP8 x EP8",
            "1x 2x2x1 (4 chips, 1 host, 8 cores): TP8 x EP8",
        ),
        (
            {
                "topology": "2x2x1",
                "instances": _POOL_TWO_INSTANCES,
                "tp": _TP_FOUR,
                "dp": _PP_TWO,
                "ep": 1,
                "pp": 1,
                "pcp": 1,
                "kv_split": 1,
            },
            "TP4 x DP2",
            "2x 2x2x1 (8 chips, 2 hosts, 16 cores): TP4 x DP2",
        ),
    ],
    ids=["single_2x2x1_tp8_ep8", "two_2x2x1_tp4_dp2"],
)
def test_format_parallelism_and_pool_label(
    pool: dict[str, object],
    expected_par: str,
    expected_label: str,
) -> None:
    """Verify format_parallelism and pool_label format slice hardware and axes."""
    assert format_parallelism(pool) == expected_par
    assert (
        pool_label(pool, chip=CHIPS["tpu7x"], topologies=TOPOLOGIES) == expected_label
    )


def test_cli_num_chips_alias_and_json_hf_config_diffs(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --num-chips alias and structured hf_config_diffs in solve JSON."""
    expected_num_chips = 4
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--num-chips",
        str(expected_num_chips),
        "--concurrency",
        "8",
    ]
    default_payload = run_cli_json(capsys, base_argv)
    assert isinstance(default_payload, dict)
    assert default_payload["budget"] == expected_num_chips
    assert default_payload["chip_budget"]["max_chips"] == expected_num_chips
    assert default_payload["candidates"]

    default_prov_diffs = default_payload["provenance"]["hf_config_diffs"]
    default_dtype_diffs = default_payload["dtypes"]["hf_config_diffs"]
    assert default_prov_diffs == default_dtype_diffs
    assert [diff["field"] for diff in default_prov_diffs] == [
        "kv_dtype",
        "state_dtype",
    ]
    assert {
        diff["field"]: (diff["effective"], diff["source"])
        for diff in default_prov_diffs
    } == {
        "kv_dtype": ("fp8", "tpu_serving_bound"),
        "state_dtype": ("bf16", "tpu_serving_bound"),
    }
    assert all(
        set(diff) == {"field", "hf_config", "effective", "source", "reason"}
        and diff["reason"]
        for diff in default_prov_diffs
    )
    assert default_payload["dtypes"]["kv_dtype"] == "fp8"
    assert default_payload["dtypes"]["kv_source"] == "tpu_serving_bound"
    assert default_payload["dtypes"]["state_dtype"] == "bf16"
    assert default_payload["dtypes"]["state_source"] == "tpu_serving_bound"

    restored_payload = run_cli_json(
        capsys, [*base_argv, "--kv-dtype", "bf16", "--state-dtype", "fp32"]
    )
    assert isinstance(restored_payload, dict)
    assert restored_payload["provenance"]["hf_config_diffs"] == []
    assert restored_payload["dtypes"]["hf_config_diffs"] == []
    assert restored_payload["dtypes"]["kv_dtype"] == "bf16"
    assert restored_payload["dtypes"]["kv_source"] == "flag"
    assert restored_payload["dtypes"]["state_dtype"] == "float32"
    assert restored_payload["dtypes"]["state_source"] == "flag"


def test_top_layouts_and_roles_preserve_rank0_opposite_anchor() -> None:
    """Keep both rank-0 layout points when opposite objective peaks on rank 0."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    top_k_limit = 3
    scenario = make_scenario(
        name="rank0-anchor-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(1, 16),
    )
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(TOPOLOGIES["2x2x1"],)),
    )
    slo_pts = [pt for pt in base_plan.candidates if pt.slo_met]
    assert len(slo_pts) >= top_k_limit
    rank0_hi_c = max(slo_pts, key=lambda pt: pt.output_throughput_per_chip)
    seen_layouts: dict[tuple[object, ...], ParetoPoint] = {}

    def _layout_key(point: ParetoPoint) -> tuple[object, ...]:
        """Return decode pool structural key for layout deduplication checks."""
        pool = point.decode_pool
        return (
            pool.topology,
            pool.tp,
            pool.dp,
            pool.ep,
            pool.pp,
            pool.pcp,
            pool.kv_split,
            pool.residual,
        )

    rank0_layout = _layout_key(rank0_hi_c)
    for pt in slo_pts:
        pt_layout = _layout_key(pt)
        if pt_layout != rank0_layout and pt_layout not in seen_layouts:
            seen_layouts[pt_layout] = pt
    other_pts = list(seen_layouts.values())
    assert len(other_pts) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE
    same_layout_fast = replace(
        rank0_hi_c,
        concurrency=1,
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip * 0.5,
        token_throughput_per_chip=rank0_hi_c.token_throughput_per_chip * 0.5,
        output_throughput_per_slice=rank0_hi_c.output_throughput_per_slice * 0.5,
        request_rate_qps=rank0_hi_c.request_rate_qps * 0.5,
        est_interactivity_tok_s=(
            max(pt.est_interactivity_tok_s for pt in slo_pts) + 50.0
        ),
        est_tpot_ms=0.5,
    )
    mid_alt = replace(
        other_pts[0],
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip * 0.9,
        token_throughput_per_chip=rank0_hi_c.token_throughput_per_chip * 0.9,
        est_interactivity_tok_s=10.0,
    )
    low_alt = replace(
        other_pts[1],
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip * 0.8,
        token_throughput_per_chip=rank0_hi_c.token_throughput_per_chip * 0.8,
        est_interactivity_tok_s=10.0,
    )
    same_key_plan = replace(
        base_plan,
        candidates=(rank0_hi_c, same_layout_fast, mid_alt, low_alt),
    )
    selected = top_layouts(same_key_plan, top_k=top_k_limit)
    assert len(selected) == top_k_limit
    assert selected == (rank0_hi_c, mid_alt, low_alt)
    assert same_layout_fast not in selected

    dominant_rank0 = replace(
        rank0_hi_c,
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip + 100.0,
        est_interactivity_tok_s=(
            max(mid_alt.est_interactivity_tok_s, low_alt.est_interactivity_tok_s) + 50.0
        ),
    )
    roles = top_layout_roles(
        (dominant_rank0, mid_alt, low_alt),
        sort_by="throughput",
    )
    assert roles[0][1] == "max_throughput+max_interactivity"

    single_ranked_plan = replace(
        base_plan,
        candidates=(rank0_hi_c, same_layout_fast),
    )
    single_ranked_top2 = top_layouts(single_ranked_plan, top_k=2)
    assert single_ranked_top2 == (rank0_hi_c,)
    assert same_layout_fast not in single_ranked_top2


def test_hbm_reserve_gb_not_shadowed_by_derived_utilization() -> None:
    """Verify explicit hbm_reserve_gb does not emit hbm_utilization provenance."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(concurrencies=(32,))
    reserve_gb = 8.0
    plan_reserve = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x1"],),
            hbm_reserve_gb=reserve_gb,
        ),
    )
    assert plan_reserve.hbm_reserve_gb == pytest.approx(reserve_gb)
    assert plan_reserve.hbm_utilization < 1.0
    payload_reserve = build_solve_payload(plan_reserve, chip=chip, model="qwen3_5")
    assert "hbm_utilization" not in payload_reserve["provenance"]
    assert plan_reserve.hbm_limit_source == "reserve_gb"

    target_util = 0.90
    plan_util = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x1"],),
            hbm_utilization=target_util,
        ),
    )
    assert plan_util.hbm_limit_source == "utilization"
    payload_util = build_solve_payload(plan_util, chip=chip, model="qwen3_5")
    assert payload_util["provenance"]["hbm_utilization"] == pytest.approx(target_util)


def test_build_solve_payload_includes_hbm_utilization_and_provenance() -> None:
    """Emit hbm_utilization on top-level payload and provenance when < 1.0."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="hbm-util-json-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(8,),
    )
    target_util = 0.85
    plan_full = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x1"],),
            hbm_reserve_gb=0.0,
            hbm_utilization=1.0,
        ),
    )
    payload_full = build_solve_payload(plan_full, chip=chip, model="qwen3_5")
    assert payload_full["hbm_utilization"] == pytest.approx(1.0)
    assert "hbm_utilization" not in payload_full["provenance"]

    plan_cap = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x1"],),
            hbm_utilization=target_util,
        ),
    )
    payload_cap = build_solve_payload(plan_cap, chip=chip, model="qwen3_5")
    assert payload_cap["hbm_utilization"] == pytest.approx(target_util)
    assert payload_cap["provenance"]["hbm_utilization"] == pytest.approx(target_util)


def test_pool_label_joins_axes_with_x_and_omits_ones() -> None:
    """Verify format_parallelism and pool_label omit size-1 axes and join with x."""
    sample_pool = {
        "instances": 1,
        "topology": "2x2x1",
        "chips_per_instance": 4,
        "tp": 8,
        "dp": 1,
        "ep": 8,
        "pp": 1,
        "pcp": 1,
        "kv_split": 4,
    }
    assert rf_pkg.format_parallelism(sample_pool) == "TP8 x EP8 x DCP4"
    label = rf_pkg.pool_label(sample_pool)
    assert label.endswith(": TP8 x EP8 x DCP4")

    all_one_pool = {
        "instances": 1,
        "topology": "1x1x1",
        "chips_per_instance": 1,
        "tp": 1,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "pcp": 1,
        "kv_split": 1,
    }
    assert rf_pkg.format_parallelism(all_one_pool) == "TP1"


def test_format_submodule_parallelism_splits_attn_and_moe() -> None:
    """format_submodule_parallelism separates Attention, PP, and MoE sharding."""
    pcp_ep_pool = {"tp": 1, "dp": 1, "ep": 8, "pp": 1, "pcp": 8, "kv_split": 1}
    assert (
        rf_pkg.format_submodule_parallelism(pcp_ep_pool, has_moe=True)
        == "Attn: PCP8 · MoE: EP8"
    )

    tp_sliced_pool = {"tp": 8, "dp": 1, "ep": 1, "pp": 1, "pcp": 1, "kv_split": 4}
    assert (
        rf_pkg.format_submodule_parallelism(tp_sliced_pool, has_moe=True)
        == "Attn: TP8 x DCP4 · MoE: TP8"
    )

    pp_pcp_ep_pool = {"tp": 1, "dp": 1, "ep": 2, "pp": 4, "pcp": 2, "kv_split": 1}
    assert (
        rf_pkg.format_submodule_parallelism(pp_pcp_ep_pool, has_moe=True)
        == "PP4 · Attn: PCP2 · MoE: EP2"
    )

    dense_tp_pool = {"tp": 8, "dp": 1, "ep": 1, "pp": 1, "pcp": 1, "kv_split": 1}
    assert rf_pkg.format_submodule_parallelism(dense_tp_pool, has_moe=False) == "TP8"


def test_ceiling_cli_disagg_allows_max_instances_without_pairs(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Allow ceiling --mode disagg --max-instances without explicit --pairs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = _write_single_slice_chip_spec(tmp_path / "chip_2x2x1.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "ceiling",
                "--config",
                str(cfg_path),
                "--chip-spec",
                str(spec_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "disagg",
                "--max-instances",
                "1",
                "--concurrency",
                "8",
                "--json",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    assert "--max-instances must be >= 2" in capsys.readouterr().err

    rows = run_cli_json(
        capsys,
        [
            "ceiling",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--max-instances",
            "2",
            "--concurrency",
            "8",
            "--json",
        ],
    )
    assert isinstance(rows, list)
    assert rows
    assert all(row["mode"] == "disagg" for row in rows)


def test_ceiling_rows_distinguish_asymmetric_disagg_pd_ratios() -> None:
    """Verify ceiling rows distinguish asymmetric P:D instance counts."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario("chat-8k1k", concurrencies=(8,))
    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=12,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    disagg_rows = emit_ceiling_rows(disagg_plan)
    assert disagg_rows
    assert "decode_instances" in disagg_rows[0]
    assert "prefill_instances" in disagg_rows[0]
    ratios = {
        (row["prefill_instances"], row["decode_instances"]) for row in disagg_rows
    }
    assert (1, 2) in ratios
    assert (2, 1) in ratios
    for row, pt in zip(disagg_rows, disagg_plan.candidates, strict=True):
        assert pt.prefill_pool is not None
        assert row["prefill_instances"] == pt.prefill_pool.instances
        assert row["decode_instances"] == pt.decode_pool.instances

    mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        scenario,
        SolveOptions(
            mode="mixed",
            max_chips=4,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    mixed_rows = emit_ceiling_rows(mixed_plan)
    assert mixed_rows
    for row, pt in zip(mixed_rows, mixed_plan.candidates, strict=True):
        assert row["prefill_instances"] is None
        assert row["decode_instances"] == pt.decode_pool.instances


def test_merge_floor_times_min_preserves_coherent_winning_bounds() -> None:
    """Merged residual FloorTimes picks one realizable mode with matching max bound."""
    replicated_floor = rf_pkg.FloorTimes(
        hbm_ms=10.0,
        matmul_ms=4.0,
        ici_ms=20.0,
        chain_ms=12.0,
        hop_latency_ms=1.0,
        hard_floor_ms=20.0,
        binding="ici",
        hbm_bound_ms=10.0,
        matmul_bound_ms=4.0,
        vector_bound_ms=2.0,
        coll_bound_ms=20.0,
    )
    sp_floor = rf_pkg.FloorTimes(
        hbm_ms=18.0,
        matmul_ms=5.0,
        ici_ms=5.0,
        chain_ms=18.0,
        hop_latency_ms=0.5,
        hard_floor_ms=18.0,
        binding="hbm",
        hbm_bound_ms=18.0,
        matmul_bound_ms=5.0,
        vector_bound_ms=2.0,
        coll_bound_ms=5.0,
    )
    merged = _merge_floor_times_min(replicated_floor, sp_floor)
    assert merged == sp_floor
    assert max(
        merged.hbm_bound_ms,
        merged.matmul_bound_ms,
        merged.vector_bound_ms,
        merged.coll_bound_ms,
    ) == pytest.approx(merged.hard_floor_ms, rel=1e-12)


def test_solve_max_instances_budget_is_zero_not_single_slice() -> None:
    """Disagg max_instances search without max_chips sets plan budget to zero."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(concurrencies=(8,))
    expected_instances = 2
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            max_chips=None,
            max_instances=expected_instances,
            include_pairs=True,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    assert serving_plan.budget_source == "max_instances"
    assert serving_plan.budget == 0
    payload = build_solve_payload(serving_plan, model="qwen3_5_397b_fp8", chip=chip)
    assert payload["budget"] == 0
    assert payload["chip_budget"]["max_chips"] is None
    assert payload["chip_budget"]["max_instances"] == expected_instances


def test_search_stats_tracks_pools_only_disagg_funnel_and_pairs_flag() -> None:
    """Verify SearchStats tracks pool funnel counts and pairs_evaluated flag."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    base_scen = make_scenario("pools-funnel-base", concurrencies=(8,))
    baseline_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        base_scen,
        SolveOptions(mode="disagg", include_pairs=False, topologies=(topo,)),
    )
    tpot_vals = sorted(
        rec.tpot_ms for rec in baseline_plan.decode_pools if rec.tpot_ms is not None
    )
    assert len(tpot_vals) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE
    mid_tpot = 0.5 * (tpot_vals[0] + tpot_vals[-1])
    slo_scen = make_scenario(
        "pools-funnel-slo", concurrencies=(8,), tpot_slo_ms=mid_tpot
    )

    pools_only_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        slo_scen,
        SolveOptions(mode="disagg", include_pairs=False, topologies=(topo,)),
    )
    pools_only_payload = build_solve_payload(pools_only_plan, chip=chip)
    pools_search = pools_only_payload["search"]
    assert pools_search is not None
    assert pools_search.get("pairs_evaluated") is False
    expected_hbm_fit = len(pools_only_plan.prefill_pools) + len(
        pools_only_plan.decode_pools
    )
    expected_slo_met = sum(
        1 for rec in pools_only_plan.prefill_pools if rec.slo_met
    ) + sum(1 for rec in pools_only_plan.decode_pools if rec.slo_met)
    assert pools_search["hbm_fit"] == expected_hbm_fit
    assert pools_search["slo_met"] == expected_slo_met
    assert 0 < expected_slo_met < expected_hbm_fit

    paired_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        slo_scen,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    paired_payload = build_solve_payload(paired_plan, chip=chip)
    paired_search = paired_payload["search"]
    assert paired_search is not None
    assert paired_search.get("pairs_evaluated") is True
    assert paired_search["hbm_fit"] == len(paired_plan.candidates)

    auto_mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        slo_scen,
        SolveOptions(mode="auto", include_pairs=False, topologies=(topo,)),
    )
    auto_payload = build_solve_payload(auto_mixed_plan, chip=chip)
    auto_search = auto_payload["search"]
    assert auto_search is not None
    assert auto_search.get("pairs_evaluated") is True
    assert auto_search["hbm_fit"] == len(auto_mixed_plan.candidates)
    assert auto_search["slo_met"] == sum(
        1 for pt in auto_mixed_plan.candidates if pt.slo_met
    )


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json"])
def test_top_layouts_unbounded_preserves_opposite_frontier_anchor_and_chip_tiebreak(
    fixture_name: str,
) -> None:
    """Preserve opposite anchor when top_k is None, tie-break chips, check frontier."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="unbounded-anchor-tiebreak",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(1, 16),
    )
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(TOPOLOGIES["2x2x1"],)),
    )
    slo_pts = [pt for pt in base_plan.candidates if pt.slo_met]
    assert len(slo_pts) >= _TOP_K_THREE
    rank0_hi_c = max(slo_pts, key=lambda pt: pt.output_throughput_per_chip)
    seen_layouts: dict[tuple[object, ...], ParetoPoint] = {}
    for pt in slo_pts:
        key = (
            pt.decode_pool.topology,
            pt.decode_pool.tp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.pp,
            pt.decode_pool.pcp,
            pt.decode_pool.kv_split,
            pt.decode_pool.residual,
        )
        if pt.decode_pool != rank0_hi_c.decode_pool and key not in seen_layouts:
            seen_layouts[key] = pt
    other_pts = [
        pt
        for pt in seen_layouts.values()
        if (
            pt.decode_pool.tp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.pp,
            pt.decode_pool.pcp,
            pt.decode_pool.kv_split,
        )
        != (
            rank0_hi_c.decode_pool.tp,
            rank0_hi_c.decode_pool.dp,
            rank0_hi_c.decode_pool.ep,
            rank0_hi_c.decode_pool.pp,
            rank0_hi_c.decode_pool.pcp,
            rank0_hi_c.decode_pool.kv_split,
        )
    ]
    assert len(other_pts) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE

    same_layout_fast = replace(
        rank0_hi_c,
        concurrency=1,
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip * 0.5,
        token_throughput_per_chip=rank0_hi_c.token_throughput_per_chip * 0.5,
        output_throughput_per_slice=rank0_hi_c.output_throughput_per_slice * 0.5,
        request_rate_qps=rank0_hi_c.request_rate_qps * 0.5,
        est_interactivity_tok_s=(
            max(pt.est_interactivity_tok_s for pt in slo_pts) + 50.0
        ),
        est_tpot_ms=0.5,
    )
    mid_alt = replace(
        other_pts[0],
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip * 0.9,
        token_throughput_per_chip=rank0_hi_c.token_throughput_per_chip * 0.9,
        est_interactivity_tok_s=10.0,
    )
    unbounded_plan = replace(
        base_plan,
        candidates=(rank0_hi_c, same_layout_fast, mid_alt),
    )
    unbounded = top_layouts(unbounded_plan, top_k=None)
    assert unbounded == (rank0_hi_c, mid_alt)
    assert same_layout_fast not in unbounded

    tied_inter = max(pt.est_interactivity_tok_s for pt in slo_pts) + 100.0
    tied_tput = rank0_hi_c.output_throughput_per_chip * 0.6
    large_opp = replace(
        other_pts[0],
        total_chips=_BUDGET_EIGHT_CHIPS,
        decode_pool=replace(other_pts[0].decode_pool, instances=2),
        est_interactivity_tok_s=tied_inter,
        output_throughput_per_chip=tied_tput,
        token_throughput_per_chip=tied_tput * 2.0,
    )
    small_opp = replace(
        other_pts[1],
        total_chips=_NUM_CHIPS_FOUR,
        est_interactivity_tok_s=tied_inter,
        output_throughput_per_chip=tied_tput,
        token_throughput_per_chip=tied_tput * 2.0,
    )
    tie_plan = replace(
        base_plan,
        candidates=(rank0_hi_c, large_opp, small_opp),
    )
    tie_selected = top_layouts(tie_plan, top_k=2)
    assert small_opp in tie_selected
    assert large_opp not in tie_selected

    dominant_rank0 = replace(
        rank0_hi_c,
        output_throughput_per_chip=rank0_hi_c.output_throughput_per_chip + 100.0,
        est_interactivity_tok_s=mid_alt.est_interactivity_tok_s + 50.0,
    )
    faster_frontier = replace(
        other_pts[1],
        est_interactivity_tok_s=dominant_rank0.est_interactivity_tok_s + 25.0,
        slo_met=True,
        slo_verdict=None,
    )
    roles_with_eligible_frontier = top_layout_roles(
        (dominant_rank0, mid_alt),
        frontier=(faster_frontier,),
        sort_by="throughput",
    )
    assert roles_with_eligible_frontier[0][1] == "max_throughput"

    ruled_out_frontier = replace(
        faster_frontier,
        slo_met=False,
        slo_verdict=SLO_VERDICT_RULED_OUT,
    )
    roles_with_ruled_out_frontier = top_layout_roles(
        (dominant_rank0, mid_alt),
        frontier=(ruled_out_frontier,),
        sort_by="throughput",
    )
    assert roles_with_ruled_out_frontier[0][1] == "max_throughput+max_interactivity"


def _candidate_identity(point: ParetoPoint) -> tuple[object, ...]:
    """Return full candidate key including mode, concurrency, and residual modes."""
    return (
        point.mode,
        point.concurrency,
        _pool_key(point.prefill_pool),
        _pool_key(point.decode_pool),
    )


@pytest.mark.parametrize(
    "fixture_name",
    ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"],
)
@pytest.mark.parametrize("mode", ["mixed", "disagg"])
def test_sort_by_invariance_on_candidates_frontier_and_funnel(
    fixture_name: str,
    mode: Literal["mixed", "disagg"],
) -> None:
    """Keep candidate set, metrics, Pareto frontier, and funnel invariant to sort_by."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    if mode == "mixed":
        scenario = make_scenario(
            name="sort-invariance-mixed",
            isl=_SORT_SCENARIO_ISL,
            osl=_SORT_SCENARIO_OSL,
            prefix_hit_rate=_RESIDUAL_PREFIX_HIT_RATE,
            concurrencies=_RESIDUAL_CONCURRENCIES,
        )
        opts_base = SolveOptions(
            mode="mixed",
            max_chips=_BUDGET_EIGHT_CHIPS,
            topologies=(TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]),
        )
    else:
        scenario = make_scenario(
            name="sort-invariance-disagg",
            isl=_SORT_SCENARIO_ISL,
            osl=_SORT_SCENARIO_OSL,
            prefix_hit_rate=0.0,
            concurrencies=_RESIDUAL_DISAGG_CONCURRENCIES,
        )
        opts_base = SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=_RESIDUAL_DISAGG_CHIPS,
            max_instances=_POOL_TWO_INSTANCES,
            topologies=(TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]),
        )

    plan_tput = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        replace(opts_base, sort_by="throughput"),
    )
    plan_inter = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        replace(opts_base, sort_by="interactivity"),
    )

    assert plan_tput.candidates
    tput_by_id = {_candidate_identity(pt): pt for pt in plan_tput.candidates}
    inter_by_id = {_candidate_identity(pt): pt for pt in plan_inter.candidates}
    assert len(tput_by_id) == len(plan_tput.candidates)
    assert len(inter_by_id) == len(plan_inter.candidates)
    assert set(tput_by_id) == set(inter_by_id)
    assert plan_tput.search == plan_inter.search
    assert plan_tput.search.core_grid >= plan_tput.search.enumerated
    assert plan_tput.search.enumerated >= plan_tput.search.hbm_fit
    assert plan_tput.search.hbm_fit == len(plan_tput.candidates)
    assert plan_tput.search.hbm_fit >= plan_tput.search.slo_met
    assert plan_tput.search.slo_met >= plan_tput.search.frontier

    for cand_id, pt_tput in tput_by_id.items():
        pt_inter = inter_by_id[cand_id]
        assert pt_tput.output_throughput_per_chip == pytest.approx(
            pt_inter.output_throughput_per_chip, rel=1e-12, abs=1e-12
        )
        assert pt_tput.est_interactivity_tok_s == pytest.approx(
            pt_inter.est_interactivity_tok_s, rel=1e-12, abs=1e-12
        )
        assert pt_tput.est_ttft_ms == pytest.approx(
            pt_inter.est_ttft_ms, rel=1e-12, abs=1e-12
        )
        assert pt_tput.est_tpot_ms == pytest.approx(
            pt_inter.est_tpot_ms, rel=1e-12, abs=1e-12
        )
        assert pt_tput.slo_met == pt_inter.slo_met
        assert pt_tput.slo_verdict == pt_inter.slo_verdict
        assert pt_tput.is_pareto == pt_inter.is_pareto

    frontier_tput = {_candidate_identity(pt) for pt in plan_tput.frontier}
    frontier_inter = {_candidate_identity(pt) for pt in plan_inter.frontier}
    assert frontier_tput == frontier_inter

    if mode == "mixed" and fixture_name == "qwen3_5_397b_fp8.json":
        residuals = {pt.decode_pool.residual for pt in plan_tput.candidates}
        assert residuals == {"replicated", "sp"}


@pytest.mark.parametrize(
    "fixture_name",
    ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"],
)
@pytest.mark.parametrize("mode", ["mixed", "disagg"])
@pytest.mark.parametrize("sort_by", ["throughput", "interactivity"])
def test_top_layouts_is_exact_deduped_prefix_across_modes(
    fixture_name: str,
    mode: Literal["mixed", "disagg"],
    sort_by: Literal["throughput", "interactivity"],
) -> None:
    """Enforce zero duplicate struct keys and exact prefix slicing in top_layouts."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="topk-prefix-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        prefix_hit_rate=_RESIDUAL_PREFIX_HIT_RATE if mode == "mixed" else 0.0,
        concurrencies=(
            _RESIDUAL_CONCURRENCIES
            if mode == "mixed"
            else _RESIDUAL_DISAGG_CONCURRENCIES
        ),
    )
    max_chips = _BUDGET_EIGHT_CHIPS if mode == "mixed" else _RESIDUAL_DISAGG_CHIPS
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode=mode,
            include_pairs=mode == "disagg",
            max_chips=max_chips,
            max_instances=_POOL_TWO_INSTANCES if mode == "disagg" else None,
            topologies=(TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]),
            sort_by=sort_by,
        ),
    )
    assert plan.candidates
    unbounded = top_layouts(plan, top_k=None)
    struct_keys = [_point_struct_key(pt) for pt in unbounded]
    assert len(set(struct_keys)) == len(unbounded)

    for limit in _TOP_K_PREFIX_LIMITS:
        sliced = top_layouts(plan, top_k=limit)
        assert sliced == unbounded[:limit]
        payload = build_solve_payload(
            plan, chip=chip, dtypes=bundle.dtypes, top_k=limit
        )
        assert len(payload["top_k"]) == len(sliced)


def test_top_k_preserves_frontier_roles_and_html_bounds() -> None:
    """Check top_k slicing preserves rank-1 frontier_role and layer1_envelope bounds."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf_pkg.CHIPS["tpu7x"]
    scenario = rf_pkg.build_example_scenario(
        "coding-agent",
        overrides=rf_pkg.ScenarioOverrides(concurrencies=(1, 16, 128), tpot_slo_ms=5.0),
    )
    plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=4),
    )
    pay_full = rf_pkg.build_solve_payload(
        plan, chip=chip, dtypes=bundle.dtypes, top_k=None
    )
    pay_k1 = rf_pkg.build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes, top_k=1)
    assert pay_full["top_k"]
    assert pay_k1["top_k"]
    assert pay_k1["top_k"][0]["frontier_role"] == pay_full["top_k"][0]["frontier_role"]
    env_full = dict(pay_full.get("layer1_envelope") or {})
    env_k1 = dict(pay_k1.get("layer1_envelope") or {})
    assert env_full.pop("truncated", None) is False
    assert env_k1.pop("truncated", None) is True
    assert env_k1 == env_full
    pay_neg = rf_pkg.build_solve_payload(
        plan, chip=chip, dtypes=bundle.dtypes, top_k=-1
    )
    assert pay_neg["top_k"] == []
    assert pay_neg["candidates"] == ()
