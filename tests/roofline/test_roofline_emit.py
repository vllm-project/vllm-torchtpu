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
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest

import vllm_torchtpu.roofline as rf_pkg
from tests.roofline import render_docs_tables
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    disagg_opts,
    eval_locked_plan,
    load_locked_bundle,
    make_scenario,
    mixed_opts,
    run_cli_json,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    CeilingRow,
    Parallel,
    ParetoPoint,
    SolveOptions,
    StepShape,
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
from vllm_torchtpu.roofline.cli import _format_point_pools_label
from vllm_torchtpu.roofline.constants import (
    CHIP_SPEC_SCHEMA,
    DEFAULT_TOP_K,
    NO_FEASIBLE_LAYOUT_WARNING,
    SLO_VERDICT_ESTIMATE_MEETS,
    SLO_VERDICT_RULED_OUT,
    SLO_VERDICT_UNDECIDED,
    SOLVE_SCHEMA,
    UNKNOWN_THINK_TIME_WARNING,
)
from vllm_torchtpu.roofline.families import (
    candidate_matches_layout,
    parse_layout_specs,
)
from vllm_torchtpu.roofline.schema import (
    PoolMeshPlan,
    _point_struct_key,
    _pool_key,
    candidate_sort_key,
    dataclass_to_dict,
    effective_slo_verdict,
)
from vllm_torchtpu.roofline.solver import _merge_floor_times_min

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_torchtpu.roofline.schema import ReferenceLayoutReport

_CEILING_KEYS: tuple[str, ...] = (
    "est_interactivity_tok_s",
    "token_throughput_per_chip",
    "output_throughput_per_chip",
    "output_throughput_per_slice",
    "request_rate_qps",
    "est_ttft_ms",
    "est_tpot_ms",
    "bound_ttft_ms",
    "bound_tpot_ms",
    "concurrency",
    "total_chips",
    "decode_instances",
    "prefill_instances",
    "mode",
    "binding_unit",
    "min_decode_seqs",
    "floor_throughput_per_chip",
    "floor_output_throughput_per_chip",
    "floor_output_throughput_per_slice",
    "floor_request_rate_qps",
    "slo_met",
    "slo_verdict",
    "is_pareto",
    "decode_topology",
    "decode_parallelism",
    "decode_residual",
    "decode_moe_dispatch",
    "decode_pp_layer_partition",
    "prefill_topology",
    "prefill_parallelism",
    "prefill_residual",
    "prefill_moe_dispatch",
    "prefill_pp_layer_partition",
)
_USAGE_EXIT_CODE: int = 2
_MIN_ENTRIES_FOR_OPPOSITE_ROLE: int = 2
_TOP_K_TWO: int = 2
_TOP_K_THREE: int = 3
_RANK_TWO: int = 2
_RANK_THREE: int = 3
_MIN_SYNTH_CANDIDATES: int = 3
_BUDGET_EIGHT_CHIPS: int = 8
_BUDGET_SIXTEEN_CHIPS: int = 16
_ASYM_PREFILL_INSTANCES: int = 2
_NUM_CHIPS_FOUR: int = 4
_CONCURRENCY_FOUR: int = 4
_KV_SPLIT_TWO: int = 2
_PP_FOUR: int = 4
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
            "--no-crossover",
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
            compute_crossovers=False,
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
        assert row["floor_output_throughput_per_slice"] == pytest.approx(
            row["floor_request_rate_qps"] * scenario.osl
        )
        assert row["floor_output_throughput_per_chip"] == pytest.approx(
            row["floor_output_throughput_per_slice"] / row["total_chips"]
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
        disagg_opts(
            TOPOLOGIES["2x2x1"],
            max_chips=8,
            include_pairs=False,
            compute_crossovers=False,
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
            "--no-crossover",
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
    scenario = make_scenario(
        "sort-roles-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=_DEFAULT_CONCURRENCIES,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(
            max_chips=_NUM_CHIPS_FOUR, sort_by=sort_by, compute_crossovers=False
        ),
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
    scenario = make_scenario(
        "top-k-presentation-check",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=_DEFAULT_CONCURRENCIES,
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="auto",
            max_chips=_BUDGET_EIGHT_CHIPS,
            compute_crossovers=False,
        ),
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
            "--no-crossover",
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
            "--no-crossover",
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
    lib_scen = make_scenario(
        "lib-max-inst",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        think_time_s=None,
        concurrencies=(_CONCURRENCY_FOUR,),
    )
    lib_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        lib_scen,
        mixed_opts(max_instances=_MAX_INSTANCES_TWO, compute_crossovers=False),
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
            "--no-crossover",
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
    base_scen = make_scenario(
        "pin-err",
        isl=_PINNED_ISL,
        osl=_PINNED_OSL,
        think_time_s=None,
        concurrencies=(_CONCURRENCY_FOUR,),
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
                compute_crossovers=False,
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
                compute_crossovers=False,
            ),
        )
    single_slo_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        base_scen,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR, compute_crossovers=False),
    )
    assert UNKNOWN_THINK_TIME_WARNING in single_slo_plan.warnings

    osl_one_tpot_only = make_scenario(
        "osl1-tpot-only-no-think",
        isl=_PINNED_ISL,
        osl=1,
        think_time_s=None,
        concurrencies=(1,),
        tpot_slo_ms=10.0,
    )
    osl_one_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        osl_one_tpot_only,
        SolveOptions(mode="mixed", max_chips=_NUM_CHIPS_FOUR, compute_crossovers=False),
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
        "--no-crossover",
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
        mixed_opts(TOPOLOGIES["2x2x1"], compute_crossovers=False),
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
        mixed_opts(
            TOPOLOGIES["2x2x1"], hbm_reserve_gb=reserve_gb, compute_crossovers=False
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
        mixed_opts(
            TOPOLOGIES["2x2x1"], hbm_utilization=target_util, compute_crossovers=False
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
        mixed_opts(
            TOPOLOGIES["2x2x1"],
            hbm_reserve_gb=0.0,
            hbm_utilization=1.0,
            compute_crossovers=False,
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
        mixed_opts(
            TOPOLOGIES["2x2x1"], hbm_utilization=target_util, compute_crossovers=False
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


def _assert_reference_peer_ranks(
    serving_plan: rf_pkg.ServingPlan,
    report: ReferenceLayoutReport,
    ref_layout_key: tuple[str | None, str],
    *,
    sort_by: Literal["throughput", "interactivity"] | None = None,
) -> None:
    """Verify reference report counts, strict peer ranks, and best point match."""
    assert report["found"] is True
    assert report["concurrency"] is not None
    assert report["point"] is not None
    same_concurrency_points = [
        point
        for point in serving_plan.candidates
        if point.concurrency == report["concurrency"]
        and (
            report["ruled_out"]
            or rf_pkg.schema.effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
        )
    ]
    axis_groups: dict[
        tuple[tuple[str, int, str] | None, tuple[str, int, str]],
        list[rf_pkg.ParetoPoint],
    ] = {}
    for point in same_concurrency_points:
        group_key = (
            (
                point.prefill_pool.topology,
                point.prefill_pool.instances,
                format_parallelism(asdict(point.prefill_pool)),
            )
            if point.prefill_pool is not None
            else None,
            (
                point.decode_pool.topology,
                point.decode_pool.instances,
                format_parallelism(asdict(point.decode_pool)),
            ),
        )
        axis_groups.setdefault(group_key, []).append(point)
    point_pref = report["point"].get("prefill_pool")
    point_dec = report["point"]["decode_pool"]
    assert isinstance(point_dec, dict)
    assert point_pref is None or isinstance(point_pref, dict)
    ref_group_key = (
        (
            str(point_pref["topology"]),
            int(point_pref["instances"]),
            format_parallelism(point_pref),
        )
        if point_pref is not None
        else None,
        (
            str(point_dec["topology"]),
            int(point_dec["instances"]),
            format_parallelism(point_dec),
        ),
    )
    assert (
        ref_group_key[0][2] if ref_group_key[0] is not None else None,
        ref_group_key[1][2],
    ) == ref_layout_key
    assert ref_group_key in axis_groups
    matching = axis_groups[ref_group_key]
    for group_points in axis_groups.values():
        for point in group_points:
            assert point.decode_floor is not None
    expected_ref_bound = min(
        candidate.decode_floor.hard_floor_ms
        for candidate in matching
        if candidate.decode_floor is not None
    )
    expected_ref_tput = max(
        candidate.output_throughput_per_chip for candidate in matching
    )
    expected_bound_rank = 1 + sum(
        1
        for key, group_points in axis_groups.items()
        if key != ref_group_key
        and min(
            point.decode_floor.hard_floor_ms
            for point in group_points
            if point.decode_floor is not None
        )
        < expected_ref_bound - 1e-9
    )
    expected_tput_rank = 1 + sum(
        1
        for key, group_points in axis_groups.items()
        if key != ref_group_key
        and max(point.output_throughput_per_chip for point in group_points)
        > expected_ref_tput + 1e-9
    )
    assert report["candidates"] == len(axis_groups)
    assert report["rank_by_tpot_bound"] == expected_bound_rank
    assert report["rank_by_estimated_throughput"] == expected_tput_rank
    assert report["point"]["concurrency"] == report["concurrency"]
    if sort_by is not None:
        expected_best = min(
            matching,
            key=lambda candidate: (
                not candidate.slo_met,
                -(
                    candidate.est_interactivity_tok_s
                    if sort_by == "interactivity"
                    else candidate.output_throughput_per_chip
                ),
                -(
                    candidate.output_throughput_per_chip
                    if sort_by == "interactivity"
                    else candidate.est_interactivity_tok_s
                ),
                candidate.total_chips,
            ),
        )
        assert report["point"]["total_chips"] == expected_best.total_chips
        assert report["point"]["output_throughput_per_chip"] == pytest.approx(
            expected_best.output_throughput_per_chip
        )
        assert report["point"]["est_interactivity_tok_s"] == pytest.approx(
            expected_best.est_interactivity_tok_s
        )


def test_ordered_candidates_distinguish_prefill_mesh_families() -> None:
    """Real disagg solve keeps distinct prefill mesh families in ordered output."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    target_concurrency = 16
    scenario = make_scenario(
        "disagg-prefill-diversity",
        isl=4096,
        osl=512,
        think_time_s=None,
        concurrencies=(target_concurrency,),
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        disagg_opts(
            max_chips=8,
            prefill_topology="2x2x1",
            decode_topology="2x2x1",
            pd_ratio=(1, 1),
            compute_crossovers=False,
        ),
    )
    ordered = rf_pkg.ordered_candidates_by_concurrency(serving_plan)
    assert target_concurrency in ordered
    prefill_meshes = {
        (
            point.prefill_pool.tp,
            point.prefill_pool.dp,
            point.prefill_pool.ep,
            point.prefill_pool.pp,
            point.prefill_pool.pcp,
        )
        for point in ordered[target_concurrency]
        if point.prefill_pool is not None
    }
    assert len(prefill_meshes) > 1
    families = rf_pkg.build_bound_families_by_concurrency(serving_plan)
    assert len(families[str(target_concurrency)]) >= len(prefill_meshes)


def test_reference_layout_rank_compares_same_concurrency_peers() -> None:
    """Reference layout ranking compares strictly against same-concurrency peers."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = make_scenario(
        "ref-rank-same-conc", think_time_s=None, concurrencies=(1, 64)
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    conc_one_points = [
        point for point in serving_plan.candidates if point.concurrency == 1
    ]
    assert len(conc_one_points) > 1
    assert len(serving_plan.candidates) > len(conc_one_points)
    report = rf_pkg.reference_layout_report(
        serving_plan,
        "TP8 x EP8",
        "",
    )
    assert report["ruled_out"] is False
    assert report["concurrency"] in (1, 64)
    _assert_reference_peer_ranks(serving_plan, report, (None, "TP8 x EP8"))


@pytest.mark.parametrize(
    ("layout_text", "options", "geom_variant", "expected_sub"),
    [
        (
            "P: PP4 / D: TP8 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "disaggregated mode",
        ),
        (
            "TP8 x EP8",
            rf_pkg.SolveOptions(mode="disagg", max_chips=8, compute_crossovers=False),
            "none",
            "single-pool layout",
        ),
        (
            "TP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "does not divide the attention heads",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
            "gdn",
            "not a valid linear-attention shard degree",
        ),
        (
            "PP999",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "exceeds model layers",
        ),
        (
            "TP2 x DCP4",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "is not physically valid for TP2",
        ),
        (
            "TP8 x EP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "is not physically divisible",
        ),
        (
            "TP4 x DP3 x EP6",
            rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
            "ep_gt_tp",
            "is not physically divisible",
        ),
        (
            "TP4 x PCP2 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "mixed layout requires PCP1",
        ),
        (
            "P: TP8 x EP8 / D: TP4 x PCP2 x EP8",
            disagg_opts(max_chips=8, include_pairs=True, compute_crossovers=False),
            "none",
            "decode pool requires PCP1",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(
                mode="mixed",
                max_chips=8,
                decode_topology="2x2x1",
                compute_crossovers=False,
            ),
            "none",
            "pinned decode topology 2x2x1",
        ),
        (
            "TP2 x DP3",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "no searched slice has that many",
        ),
        (
            "TP16 x EP16",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "exceeding max_chips=4",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            disagg_opts(max_chips=8, pd_ratio=(2, 2), compute_crossovers=False),
            "none",
            "exceeding max_chips=8",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            disagg_opts(max_chips=4, include_pairs=True, compute_crossovers=False),
            "none",
            "1P+1D",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            disagg_opts(
                max_chips=32, pd_ratio=(2, 2), max_instances=3, compute_crossovers=False
            ),
            "none",
            "exceeding max_instances=3",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            disagg_opts(max_chips=32, max_instances=1, compute_crossovers=False),
            "none",
            "exceeding max_instances=1",
        ),
        (
            "P: TP8 x EP8 / D: TP8 x EP8",
            disagg_opts(max_chips=8, include_pairs=False, compute_crossovers=False),
            "none",
            "pair candidates are off",
        ),
        (
            "TP8 x EP8",
            rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
            "none",
            "enumerated, but no searched point",
        ),
    ],
)
def test_parse_layout_and_explain_rejection_diagnostics(
    layout_text: str,
    options: rf_pkg.SolveOptions,
    geom_variant: Literal["none", "gdn", "ep_gt_tp"],
    expected_sub: str,
) -> None:
    """Verify explain_layout_rejection names the exact failing physical rule."""
    geometry = load_locked_bundle("qwen3_5_397b_fp8.json").geometry
    if geom_variant == "gdn":
        geometry = replace(geometry, linear_v_heads=8, linear_k_heads=4)
    elif geom_variant == "ep_gt_tp":
        geometry = replace(
            geometry,
            num_heads=16,
            num_kv_heads=4,
            num_experts=12,
            layer_types=("full_attention",) * 4,
            num_layers=4,
        )
    topos = tuple(rf_pkg.TOPOLOGIES.values())
    reason = rf_pkg.explain_layout_rejection(
        geometry, rf_pkg.parse_layout(layout_text), topos, options
    )
    assert expected_sub in reason


@pytest.mark.parametrize(
    ("bad_layout", "expected_msg"),
    [
        ("", "empty layout text"),
        ("   ", "empty layout text"),
        ("TP8 x QP2", "unknown parallelism axis"),
        ("TP4 x TP2", "axis given twice"),
        ("TP0", "at least 1"),
        ("TPbad", "malformed parallelism axis token"),
        ("P: TP8 / D: TP8 / D: TP4", "requires two parts separated by '/'"),
        ("X: TP8 / D: TP8", "unrecognized pool prefix"),
        ("P: TP8 / X: TP8", "unrecognized pool prefix"),
        ("P: TP8", "needs a decode part"),
    ],
    ids=[
        "empty",
        "whitespace",
        "unknown_axis",
        "duplicate_axis",
        "zero_degree",
        "malformed_token",
        "three_parts",
        "bad_prefill_prefix",
        "bad_decode_prefix",
        "missing_decode_part",
    ],
)
def test_parse_layout_rejects_invalid_specs(
    bad_layout: str,
    expected_msg: str,
) -> None:
    """Verify parse_layout raises ValueError with specific messages on bad inputs."""
    with pytest.raises(ValueError, match=expected_msg):
        rf_pkg.parse_layout(bad_layout)


def test_strict_rank_ties_and_directions() -> None:
    """Verify strict_rank handles ties and both optimization directions."""
    assert (
        rf_pkg.strict_rank(10.0, [5.0, 10.0, 10.0, 20.0], lower_is_better=True)
        == _RANK_TWO
    )
    assert (
        rf_pkg.strict_rank(10.0, [5.0, 10.0, 15.0, 20.0], lower_is_better=False)
        == _RANK_THREE
    )
    assert rf_pkg.strict_rank(5.0, [5.0, 5.0], lower_is_better=True) == 1
    assert rf_pkg.strict_rank(20.0, [20.0, 20.0], lower_is_better=False) == 1


def test_parse_layout_valid_and_cli_reference_rejection(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover valid D:/P: parse_layout syntax and CLI --reference-layout diagnostics."""
    parsed_pd = rf_pkg.parse_layout("P: PP4 x EP1 / D: TP8 x EP8 x DCP2")
    assert parsed_pd["prefill"]["pp"] == _PP_FOUR
    assert parsed_pd["decode"]["tp"] == _TP_EIGHT
    assert parsed_pd["decode"]["kv_split"] == _KV_SPLIT_TWO
    parsed_d = rf_pkg.parse_layout("D: TP8 x EP8")
    assert "prefill" not in parsed_d
    assert parsed_d["decode"]["tp"] == _TP_EIGHT
    assert parsed_d["decode"]["ep"] == _TP_EIGHT

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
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
                "1",
                "--reference-layout",
                "TP8 x QP2",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    capsys.readouterr()

    base_argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "1",
        "--reference-layout",
        "TP4 x PCP2 x EP8",
    ]
    payload = run_cli_json(capsys, base_argv)
    assert isinstance(payload, dict)
    assert payload["reference"]["found"] is False
    assert "PCP1" in payload["reference"]["rejected_by"]

    assert cli.main(base_argv) == 0
    text_out = capsys.readouterr().out
    assert "not found" in text_out
    assert "PCP1" in text_out


def test_concurrency_top_k_never_crowns_slo_failing_points() -> None:
    """concurrency_top_k labels SLO-failing candidates as ruled_out, never frontier."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    base_scenario = make_scenario(
        "slo-split-probe", think_time_s=None, concurrencies=(16,)
    )
    base_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        base_scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
    )
    tpots = sorted(point.est_tpot_ms for point in base_plan.candidates)
    assert len(tpots) >= _MIN_SYNTH_CANDIDATES
    mid_tpot = 0.5 * (tpots[0] + tpots[-1])

    mixed_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        replace(base_scenario, name="slo-split-mixed", tpot_slo_ms=mid_tpot),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
    )
    mixed_payload = build_solve_payload(
        mixed_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    entries = mixed_payload["concurrency_top_k"]["16"]
    assert any(entry["point"]["slo_met"] for entry in entries)
    assert any(not entry["point"]["slo_met"] for entry in entries)
    for entry in entries:
        if not entry["point"]["slo_met"]:
            expected_role = entry["point"].get("slo_verdict", "ruled_out")
            assert entry["frontier_role"] == expected_role
        else:
            assert entry["frontier_role"] not in ("ruled_out", "undecided")

    impossible_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        replace(base_scenario, name="slo-split-none", tpot_slo_ms=0.001),
        rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    impossible_payload = build_solve_payload(
        impossible_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    impossible_entries = impossible_payload["concurrency_top_k"]["16"]
    assert impossible_entries
    assert all(entry["frontier_role"] == "ruled_out" for entry in impossible_entries)


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_bound_families_apply_speculative_accept_len(fixture_name: str) -> None:
    """Speculative decode bound families divide TPOT lower bound by accept_len."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = make_scenario(
        "spec-decode-bound-family",
        prefix_hit_rate=0.5,
        accept_len=3.0,
        think_time_s=None,
        concurrencies=(1, 16),
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
    )
    families_by_conc = rf_pkg.build_bound_families_by_concurrency(serving_plan)
    assert families_by_conc
    for entries in families_by_conc.values():
        assert entries
        prev_bound = 0.0
        for entry in entries:
            min_bound = entry["min_bound_tpot_ms"]
            assert min_bound is not None
            assert min_bound > 0.0
            expected_min = min(
                member["decode_floor"]["hard_floor_ms"] / 3.0
                for member in entry["members"]
            )
            assert min_bound == pytest.approx(expected_min)
            assert min_bound >= prev_bound - 1e-9
            prev_bound = min_bound
            for member in entry["members"]:
                est_tpot = member["est_tpot_ms"]
                assert isinstance(est_tpot, (int, float))
                assert min_bound <= est_tpot + 1e-6


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pool_only_disagg_families_rank_roles_separately_and_render_clean_html(
    fixture_name: str,
) -> None:
    """Pool-only disagg ranks decode and prefill separately with clean HTML members."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = make_scenario("pool-only-disagg", think_time_s=None, concurrencies=(4,))
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        disagg_opts(max_chips=8, include_pairs=False, compute_crossovers=False),
    )
    payload = build_solve_payload(
        serving_plan, chip=rf_pkg.CHIPS["tpu7x"], dtypes=dtypes
    )
    families = payload["bound_families_by_concurrency"]["4"]
    decode_entries = [entry for entry in families if entry["family"][0] == "decode"]
    prefill_entries = [entry for entry in families if entry["family"][0] == "prefill"]
    assert decode_entries
    assert prefill_entries
    assert families[: len(decode_entries)] == decode_entries
    assert [entry["rank"] for entry in decode_entries] == list(
        range(1, len(decode_entries) + 1)
    )
    assert [entry["rank"] for entry in prefill_entries] == list(
        range(1, len(prefill_entries) + 1)
    )
    for entry in decode_entries:
        assert entry["min_bound_tpot_ms"] is not None
        assert entry["min_bound_ttft_ms"] is None
    for entry in prefill_entries:
        assert entry["min_bound_tpot_ms"] is None
        assert entry["min_bound_ttft_ms"] is not None
    html = rf_pkg.render_html(payload)
    assert "{'role'" not in html
    assert "{&#x27;role&#x27;" not in html


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("sort_by", ["throughput", "interactivity"])
def test_reference_layout_multi_ratio_disagg_and_sort_by(
    fixture_name: str,
    sort_by: Literal["throughput", "interactivity"],
) -> None:
    """Multi-ratio disagg reference ranking uses symmetric floor and peer count."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    topo_2x2x2 = rf_pkg.TOPOLOGIES["2x2x2"]
    scenario = make_scenario(
        "disagg-multi-ratio", think_time_s=None, concurrencies=(_CONCURRENCY_FOUR,)
    )
    serving_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        disagg_opts(
            topo_2x2x2, max_chips=24, sort_by=sort_by, compute_crossovers=False
        ),
    )
    assert serving_plan.candidates
    sample = serving_plan.candidates[0]
    assert sample.prefill_pool is not None
    prefill_label = rf_pkg.format_parallelism(asdict(sample.prefill_pool))
    decode_label = rf_pkg.format_parallelism(asdict(sample.decode_pool))
    layout_text = f"P: {prefill_label} / D: {decode_label}"
    report = rf_pkg.reference_layout_report(
        serving_plan,
        layout_text,
        "",
    )
    assert report["concurrency"] == _CONCURRENCY_FOUR
    _assert_reference_peer_ranks(
        serving_plan,
        report,
        (prefill_label, decode_label),
        sort_by=sort_by,
    )


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_top_k_one_preserves_reference_and_interactivity_roles(
    fixture_name: str,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --top-k 1 keeps families and valid reference layout, honoring --sort-by."""
    cfg_path = locked_config_path(fixture_name)
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    scenario = rf_pkg.build_example_scenario(
        "chat-8k1k",
        overrides=rf_pkg.ScenarioOverrides(concurrencies=(1, 4)),
    )
    full_plan = rf_pkg.solve_serving_plan(
        geometry,
        dtypes,
        rf_pkg.CHIPS["tpu7x"],
        scenario,
        mixed_opts(max_chips=8, sort_by="interactivity", compute_crossovers=False),
    )
    full_families = rf_pkg.build_bound_families_by_concurrency(full_plan)
    ref_candidate = full_plan.candidates[-1]
    ref_layout = rf_pkg.format_parallelism(asdict(ref_candidate.decode_pool))
    payload = run_cli_json(
        capsys,
        [
            "solve",
            "--no-crossover",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,4",
            "--sort-by",
            "interactivity",
            "--top-k",
            "1",
            "--reference-layout",
            ref_layout,
        ],
    )
    assert isinstance(payload, dict)
    assert payload["reference"]["found"] is True
    assert payload["reference"]["concurrency"] in (1, 4)
    assert "launch" not in payload["reference"]
    assert len(payload["bound_families_by_concurrency"]["1"]) == len(full_families["1"])
    concurrency_top_k = payload["concurrency_top_k"]["1"]
    assert len(concurrency_top_k) == 1
    assert concurrency_top_k[0]["frontier_role"] in (
        "max_interactivity",
        "max_interactivity+max_throughput",
    )
    assert concurrency_top_k[0]["margin_vs_rank1_pct"] == 0.0

    text_exit_code = cli.main(
        [
            "solve",
            "--no-crossover",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,4",
            "--sort-by",
            "interactivity",
            "--top-k",
            "1",
            "--reference-layout",
            ref_layout,
        ]
    )
    assert text_exit_code == 0
    text_out = capsys.readouterr().out
    assert f"reference {ref_layout}: c=" in text_out


def test_per_concurrency_frontier_and_roles_computed_before_top_k() -> None:
    """Per-concurrency frontier and roles evaluate all candidates before top_k slice."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("conc-top-k-before-roles", concurrencies=(1, 16))
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    points_by_concurrency: dict[int, list[rf_pkg.ParetoPoint]] = {}
    for point in base_plan.candidates:
        points_by_concurrency.setdefault(point.concurrency, []).append(point)
    synth_candidates: list[rf_pkg.ParetoPoint] = []
    synth_frontier: list[rf_pkg.ParetoPoint] = []
    equal_bound_ms = 10.0
    for concurrency in (1, 16):
        concurrency_points = points_by_concurrency[concurrency]
        assert len(concurrency_points) >= _MIN_SYNTH_CANDIDATES
        throughput_point = replace(
            concurrency_points[0],
            output_throughput_per_chip=500.0,
            token_throughput_per_chip=500.0,
            est_interactivity_tok_s=10.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        knee_point = replace(
            concurrency_points[1],
            output_throughput_per_chip=400.0,
            token_throughput_per_chip=400.0,
            est_interactivity_tok_s=20.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        interactivity_point = replace(
            concurrency_points[2],
            output_throughput_per_chip=200.0,
            token_throughput_per_chip=200.0,
            est_interactivity_tok_s=100.0,
            bound_tpot_ms=equal_bound_ms,
            slo_met=True,
            slo_verdict="estimate_meets",
        )
        synth_candidates.extend((throughput_point, knee_point, interactivity_point))
        synth_frontier.extend((throughput_point, knee_point, interactivity_point))
    synth_plan = replace(
        base_plan,
        candidates=tuple(synth_candidates),
        frontier=tuple(synth_frontier),
        sort_by="throughput",
    )
    full_payload = build_solve_payload(synth_plan, chip=chip, top_k=None)
    top1_payload = build_solve_payload(synth_plan, chip=chip, top_k=1)
    top2_payload = build_solve_payload(synth_plan, chip=chip, top_k=2)

    assert len(top1_payload["frontier"]) == len(full_payload["frontier"])
    for concurrency_key in ("1", "16"):
        full_entries = full_payload["concurrency_top_k"][concurrency_key]
        assert [entry["frontier_role"] for entry in full_entries] == [
            "max_throughput",
            "balanced_knee",
            "max_interactivity",
        ]
        top1_entries = top1_payload["concurrency_top_k"][concurrency_key]
        assert len(top1_entries) == 1
        assert top1_entries == full_entries[:1]
        top2_entries = top2_payload["concurrency_top_k"][concurrency_key]
        assert len(top2_entries) == _TOP_K_TWO
        assert top2_entries == full_entries[:_TOP_K_TWO]
        assert top2_entries[1]["frontier_role"] == "balanced_knee"


def test_bound_family_binding_matches_members_zero_on_tpot_floor_ties() -> None:
    """Verify family binding matches members[0] across TPOT-floor ties."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("family-tie-break", concurrencies=(4,))
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(TOPOLOGIES["2x2x1"], compute_crossovers=False),
    )
    sample = next(pt for pt in base_plan.candidates if pt.decode_floor is not None)
    assert sample.decode_floor is not None
    tied_floor = replace(sample.decode_floor, hard_floor_ms=1.5)
    same_family_a = replace(
        sample,
        decode_floor=tied_floor,
        est_ttft_ms=50.0,
        output_throughput_per_chip=200.0,
        binding="matmul",
    )
    same_family_b = replace(
        sample,
        decode_floor=tied_floor,
        est_ttft_ms=20.0,
        output_throughput_per_chip=150.0,
        binding="hbm",
    )
    same_family_c = replace(
        sample,
        decode_floor=tied_floor,
        est_ttft_ms=20.0,
        output_throughput_per_chip=300.0,
        binding="vector",
    )
    tied_plan = replace(
        base_plan,
        candidates=(same_family_a, same_family_b, same_family_c),
    )
    families = rf_pkg.build_bound_families_by_concurrency(tied_plan)["4"]
    assert len(families) == 1
    entry = families[0]
    assert entry["binding"] == entry["members"][0]["binding"]
    assert entry["binding"] == "vector"


_TOP_K_FIVE: int = 5


def test_top_layouts_bounded_top_k_preserves_fastest_and_min_bound_anchors() -> None:
    """Bounded top_k keeps fastest at slot -1 and injects min_tpot_bound."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        rf_pkg.CHIPS["tpu7x"],
        make_scenario("anchor-collision", concurrencies=(16,)),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
    )
    assert len(base_plan.candidates) >= _TOP_K_FIVE
    base_pts = list(base_plan.candidates[:_TOP_K_FIVE])

    # Case 1: fastest sits at ranked[top_k - 1] (index 2 for top_k=3),
    # while index 4 has the lowest bound_tpot_ms -> min_tpot_bound replaces index 1.
    p0 = replace(
        base_pts[0],
        output_throughput_per_chip=500.0,
        token_throughput_per_chip=500.0,
        est_interactivity_tok_s=50.0,
        bound_tpot_ms=10.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p1 = replace(
        base_pts[1],
        output_throughput_per_chip=400.0,
        token_throughput_per_chip=400.0,
        est_interactivity_tok_s=60.0,
        bound_tpot_ms=9.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p2_fastest = replace(
        base_pts[2],
        output_throughput_per_chip=300.0,
        token_throughput_per_chip=300.0,
        est_interactivity_tok_s=200.0,
        bound_tpot_ms=8.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p3 = replace(
        base_pts[3],
        output_throughput_per_chip=200.0,
        token_throughput_per_chip=200.0,
        est_interactivity_tok_s=70.0,
        bound_tpot_ms=7.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    p4_min_bound = replace(
        base_pts[4],
        output_throughput_per_chip=100.0,
        token_throughput_per_chip=100.0,
        est_interactivity_tok_s=80.0,
        bound_tpot_ms=2.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    syn_plan = replace(
        base_plan,
        candidates=(p0, p1, p2_fastest, p3, p4_min_bound),
        frontier=(p0, p2_fastest),
        sort_by="throughput",
    )
    top3 = rf_pkg.top_layouts(syn_plan, top_k=_TOP_K_THREE)
    assert len(top3) == _TOP_K_THREE
    assert [pt.output_throughput_per_chip for pt in top3] == [500.0, 400.0, 300.0]
    assert top3 == rf_pkg.top_layouts(syn_plan, top_k=None)[:_TOP_K_THREE]
    roles = {
        pt.output_throughput_per_chip: role
        for pt, role, _ in rf_pkg.top_layout_roles(
            top3, syn_plan.frontier, sort_by="throughput"
        )
    }
    assert roles[500.0] == "max_throughput"
    assert roles[300.0] == "max_interactivity"

    # Case 2: both fastest (index 3) and min_tpot_bound (index 4) stay outside
    # the top-3 prefix rather than being injected out of rank order.
    p2_mid = replace(p2_fastest, est_interactivity_tok_s=65.0)
    p3_fastest = replace(p3, est_interactivity_tok_s=220.0)
    syn_both = replace(
        syn_plan,
        candidates=(p0, p1, p2_mid, p3_fastest, p4_min_bound),
        frontier=(p0, p3_fastest),
    )
    top3_both = rf_pkg.top_layouts(syn_both, top_k=_TOP_K_THREE)
    assert [pt.output_throughput_per_chip for pt in top3_both] == [500.0, 400.0, 300.0]
    assert top3_both == rf_pkg.top_layouts(syn_both, top_k=None)[:_TOP_K_THREE]


_TIE_TPOT_BOUND_MS: float = 10.0
_LOW_BOUND_TTFT_MS: float = 20.0
_HIGH_BOUND_TTFT_MS: float = 80.0
_LOW_EST_TTFT_MS: float = 100.0
_HIGH_EST_TTFT_MS: float = 500.0
_FALLBACK_EST_TTFT_MS: float = 15.0
_SINGLE_FAMILY_COUNT: int = 1


def test_bound_family_tie_breaks_best_point_on_ttft_floor() -> None:
    """When TPOT floors tie, best_point picks lower bound_ttft_ms over est_ttft_ms."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        rf_pkg.CHIPS["tpu7x"],
        make_scenario("ttft-tie-break", concurrencies=(16,)),
        rf_pkg.SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
    )
    assert base_plan.candidates
    base_pt = base_plan.candidates[0]

    pt_low_bound_ttft = replace(
        base_pt,
        bound_tpot_ms=_TIE_TPOT_BOUND_MS,
        envelope_tpot_ms=0.0,
        bound_ttft_ms=_LOW_BOUND_TTFT_MS,
        est_ttft_ms=_HIGH_EST_TTFT_MS,
        binding="hbm",
        output_throughput_per_chip=100.0,
        token_throughput_per_chip=100.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    pt_low_est_ttft = replace(
        base_pt,
        bound_tpot_ms=_TIE_TPOT_BOUND_MS,
        envelope_tpot_ms=0.0,
        bound_ttft_ms=_HIGH_BOUND_TTFT_MS,
        est_ttft_ms=_LOW_EST_TTFT_MS,
        binding="matmul",
        output_throughput_per_chip=400.0,
        token_throughput_per_chip=400.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    families = rf_pkg.build_bound_families_by_concurrency(
        replace(
            base_plan,
            candidates=(pt_low_est_ttft, pt_low_bound_ttft),
            frontier=(pt_low_est_ttft,),
        )
    )
    conc_families = families["16"]
    assert len(conc_families) == _SINGLE_FAMILY_COUNT
    assert conc_families[0]["binding"] == "hbm"
    assert conc_families[0]["min_bound_ttft_ms"] == pytest.approx(_LOW_BOUND_TTFT_MS)

    pt_fallback = replace(
        pt_low_est_ttft,
        bound_ttft_ms=0.0,
        est_ttft_ms=_FALLBACK_EST_TTFT_MS,
        binding="vector",
    )
    fallback_families = rf_pkg.build_bound_families_by_concurrency(
        replace(
            base_plan,
            candidates=(pt_low_bound_ttft, pt_fallback),
            frontier=(pt_fallback,),
        )
    )
    fallback_conc_families = fallback_families["16"]
    assert len(fallback_conc_families) == _SINGLE_FAMILY_COUNT
    assert fallback_conc_families[0]["binding"] == "vector"
    assert fallback_conc_families[0]["min_bound_ttft_ms"] == pytest.approx(
        _FALLBACK_EST_TTFT_MS
    )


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
        disagg_opts(TOPOLOGIES["2x2x1"], max_chips=12, compute_crossovers=False),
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
        mixed_opts(TOPOLOGIES["2x2x1"], max_chips=4, compute_crossovers=False),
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
        disagg_opts(
            TOPOLOGIES["2x2x1"],
            max_chips=None,
            max_instances=expected_instances,
            compute_crossovers=False,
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
        disagg_opts(topo, include_pairs=False, compute_crossovers=False),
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
        disagg_opts(topo, include_pairs=False, compute_crossovers=False),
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
        disagg_opts(topo, max_chips=topo.num_chips * 2, compute_crossovers=False),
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
        SolveOptions(
            mode="auto",
            include_pairs=False,
            topologies=(topo,),
            compute_crossovers=False,
        ),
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
        mixed_opts(TOPOLOGIES["2x2x1"], compute_crossovers=False),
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
    tied_floor_out = max(
        other_pts[0].floor_output_throughput_per_chip,
        other_pts[1].floor_output_throughput_per_chip,
    )
    large_opp = replace(
        other_pts[0],
        total_chips=_BUDGET_EIGHT_CHIPS,
        decode_pool=replace(other_pts[0].decode_pool, instances=2),
        est_interactivity_tok_s=tied_inter,
        output_throughput_per_chip=tied_tput,
        token_throughput_per_chip=tied_tput * 2.0,
        floor_output_throughput_per_chip=tied_floor_out,
    )
    small_opp = replace(
        other_pts[1],
        total_chips=_NUM_CHIPS_FOUR,
        est_interactivity_tok_s=tied_inter,
        output_throughput_per_chip=tied_tput,
        token_throughput_per_chip=tied_tput * 2.0,
        floor_output_throughput_per_chip=tied_floor_out,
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
        opts_base = mixed_opts(
            (TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]),
            max_chips=_BUDGET_EIGHT_CHIPS,
            compute_crossovers=False,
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
            compute_crossovers=False,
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
            compute_crossovers=False,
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


def test_bound_family_ranks_are_order_and_sort_by_invariant_and_prefer_pareto() -> None:
    """Family and member rankings stay total, sort_by-invariant, and Pareto-first."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("family-order-invariance", concurrencies=(16,))
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    distinct_families: dict[tuple[object, ...], ParetoPoint] = {}
    for pt in base_plan.candidates:
        if pt.decode_floor is None:
            continue
        fam_key = (
            pt.decode_pool.topology,
            pt.decode_pool.instances,
            pt.decode_pool.tp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.pp,
            pt.decode_pool.pcp,
        )
        distinct_families.setdefault(fam_key, pt)
    assert len(distinct_families) >= _MIN_SYNTH_CANDIDATES
    sample_a, sample_b, sample_c = list(distinct_families.values())[:3]
    assert sample_a.decode_floor is not None
    assert sample_b.decode_floor is not None
    assert sample_c.decode_floor is not None
    tied_floor_ms = 2.0
    tied_ttft_ms = 20.0
    fam_a_pareto = replace(
        sample_a,
        decode_pool=replace(sample_a.decode_pool, kv_split=1),
        decode_floor=replace(sample_a.decode_floor, hard_floor_ms=tied_floor_ms),
        bound_tpot_ms=tied_floor_ms,
        envelope_tpot_ms=tied_floor_ms,
        bound_ttft_ms=tied_ttft_ms,
        envelope_ttft_ms=tied_ttft_ms,
        est_ttft_ms=tied_ttft_ms,
        output_throughput_per_chip=200.0,
        est_interactivity_tok_s=100.0,
        is_pareto=True,
        slo_met=True,
        slo_verdict="estimate_meets",
        binding="hbm",
    )
    fam_a_non_pareto = replace(
        sample_a,
        decode_pool=replace(sample_a.decode_pool, kv_split=_KV_SPLIT_TWO),
        decode_floor=replace(sample_a.decode_floor, hard_floor_ms=tied_floor_ms),
        bound_tpot_ms=tied_floor_ms,
        envelope_tpot_ms=tied_floor_ms,
        bound_ttft_ms=tied_ttft_ms,
        envelope_ttft_ms=tied_ttft_ms,
        est_ttft_ms=tied_ttft_ms,
        output_throughput_per_chip=250.0,
        est_interactivity_tok_s=80.0,
        is_pareto=False,
        slo_met=True,
        slo_verdict="estimate_meets",
        binding="matmul",
    )
    fam_b_non_pareto = replace(
        sample_b,
        decode_floor=replace(sample_b.decode_floor, hard_floor_ms=tied_floor_ms),
        bound_tpot_ms=tied_floor_ms,
        envelope_tpot_ms=tied_floor_ms,
        bound_ttft_ms=tied_ttft_ms,
        envelope_ttft_ms=tied_ttft_ms,
        est_ttft_ms=tied_ttft_ms,
        output_throughput_per_chip=300.0,
        est_interactivity_tok_s=150.0,
        is_pareto=False,
        slo_met=True,
        slo_verdict="estimate_meets",
        binding="vector",
    )
    fam_c_pareto = replace(
        sample_c,
        decode_floor=replace(sample_c.decode_floor, hard_floor_ms=tied_floor_ms),
        bound_tpot_ms=tied_floor_ms,
        envelope_tpot_ms=tied_floor_ms,
        bound_ttft_ms=tied_ttft_ms,
        envelope_ttft_ms=tied_ttft_ms,
        est_ttft_ms=tied_ttft_ms,
        output_throughput_per_chip=200.0,
        est_interactivity_tok_s=200.0,
        is_pareto=True,
        slo_met=True,
        slo_verdict="estimate_meets",
        binding="ici",
    )

    fwd_cands = (fam_a_non_pareto, fam_a_pareto, fam_b_non_pareto, fam_c_pareto)
    rev_cands = tuple(reversed(fwd_cands))
    fwd_tput = rf_pkg.build_bound_families_by_concurrency(
        replace(base_plan, candidates=fwd_cands, sort_by="throughput")
    )["16"]
    rev_tput = rf_pkg.build_bound_families_by_concurrency(
        replace(base_plan, candidates=rev_cands, sort_by="throughput")
    )["16"]
    fwd_inter = rf_pkg.build_bound_families_by_concurrency(
        replace(base_plan, candidates=fwd_cands, sort_by="interactivity")
    )["16"]

    def _sig(entries: list[rf_pkg.schema.BoundFamilyEntry]) -> list[tuple[object, ...]]:
        """Extract deterministic ranking signature for bound-family ordering checks."""
        return [
            (
                entry["rank"],
                entry["family"],
                entry["binding"],
                tuple(bool(member["is_pareto"]) for member in entry["members"]),
            )
            for entry in entries
        ]

    assert _sig(fwd_tput) == _sig(rev_tput)
    assert _sig(fwd_tput) == _sig(fwd_inter)
    assert fwd_tput[0]["members"][0]["is_pareto"] is True
    assert fwd_tput[0]["members"][0]["binding"] == "hbm"
    assert fwd_tput[-1]["binding"] == "vector"

    pool_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(
            TOPOLOGIES["2x2x1"],
            include_pairs=False,
            max_chips=_BUDGET_EIGHT_CHIPS,
            compute_crossovers=False,
        ),
    )
    dec_fams: dict[tuple[object, ...], rf_pkg.PoolFloorRecord] = {}
    for rec in pool_plan.decode_pools:
        key = (
            rec.pool.topology,
            rec.pool.instances,
            rec.pool.tp,
            rec.pool.dp,
            rec.pool.ep,
            rec.pool.pp,
            rec.pool.pcp,
        )
        dec_fams.setdefault(key, rec)
    assert len(dec_fams) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE
    dec_a, dec_b = list(dec_fams.values())[:2]
    pool_a_pareto = replace(
        dec_a,
        pool=replace(dec_a.pool, kv_split=1),
        tpot_floor_ms=1.5,
        output_throughput_per_chip=180.0,
        is_pareto=True,
        slo_met=True,
        binding="hbm",
    )
    pool_a_non_pareto = replace(
        dec_a,
        pool=replace(dec_a.pool, kv_split=_KV_SPLIT_TWO),
        tpot_floor_ms=1.5,
        output_throughput_per_chip=260.0,
        is_pareto=False,
        slo_met=True,
        binding="matmul",
    )
    pool_b_non_pareto = replace(
        dec_b,
        tpot_floor_ms=1.5,
        output_throughput_per_chip=320.0,
        is_pareto=False,
        slo_met=True,
        binding="vector",
    )
    fwd_pools = (pool_a_non_pareto, pool_a_pareto, pool_b_non_pareto)
    rev_pools = tuple(reversed(fwd_pools))
    pool_fwd = rf_pkg.build_bound_families_by_concurrency(
        replace(pool_plan, candidates=(), prefill_pools=(), decode_pools=fwd_pools)
    )["16"]
    pool_rev = rf_pkg.build_bound_families_by_concurrency(
        replace(pool_plan, candidates=(), prefill_pools=(), decode_pools=rev_pools)
    )["16"]
    assert _sig(pool_fwd) == _sig(pool_rev)
    assert pool_fwd[0]["members"][0]["is_pareto"] is True
    assert pool_fwd[0]["binding"] == "hbm"
    assert pool_fwd[1]["binding"] == "vector"


def test_reference_layout_distinguishes_pd_ratios_and_instance_counts() -> None:
    """Reference peer grouping distinguishes P:D ratios and instance counts."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("ref-pd-instances", concurrencies=(_CONCURRENCY_FOUR,))
    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(TOPOLOGIES["2x2x1"], max_chips=12, compute_crossovers=False),
    )
    by_axes: dict[tuple[str, str], list[ParetoPoint]] = {}
    for pt in disagg_plan.candidates:
        assert pt.prefill_pool is not None
        pair_key = (
            format_parallelism(asdict(pt.prefill_pool)),
            format_parallelism(asdict(pt.decode_pool)),
        )
        by_axes.setdefault(pair_key, []).append(pt)
    multi_ratio_key = next(
        key
        for key, pts in by_axes.items()
        if len(
            {
                (
                    pt.prefill_pool.instances if pt.prefill_pool is not None else 0,
                    pt.decode_pool.instances,
                )
                for pt in pts
            }
        )
        >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE
    )
    layout_text = f"P: {multi_ratio_key[0]} / D: {multi_ratio_key[1]}"
    disagg_report = rf_pkg.reference_layout_report(disagg_plan, layout_text, "")
    expected_groups = {
        (
            pt.mode,
            (
                pt.prefill_pool.topology,
                pt.prefill_pool.instances,
                format_parallelism(asdict(pt.prefill_pool)),
            )
            if pt.prefill_pool is not None
            else None,
            (
                pt.decode_pool.topology,
                pt.decode_pool.instances,
                format_parallelism(asdict(pt.decode_pool)),
            ),
        )
        for pt in disagg_plan.candidates
    }
    assert disagg_report["candidates"] == len(expected_groups)

    mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    cands = [pt for pt in mixed_plan.candidates if pt.decode_floor is not None]
    assert len(cands) >= _MIN_ENTRIES_FOR_OPPOSITE_ROLE
    base_a = cands[0]
    base_b = next(
        pt
        for pt in cands[1:]
        if format_parallelism(asdict(pt.decode_pool))
        != format_parallelism(asdict(base_a.decode_pool))
    )
    assert base_a.decode_floor is not None
    assert base_b.decode_floor is not None
    one_inst = replace(
        base_a,
        total_chips=base_a.decode_pool.chips_per_instance,
        decode_pool=replace(base_a.decode_pool, instances=1),
        decode_floor=replace(base_a.decode_floor, hard_floor_ms=10.0),
        bound_tpot_ms=10.0,
        envelope_tpot_ms=10.0,
        output_throughput_per_chip=100.0,
        est_interactivity_tok_s=10.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    four_inst = replace(
        base_a,
        total_chips=4 * base_a.decode_pool.chips_per_instance,
        decode_pool=replace(base_a.decode_pool, instances=4),
        decode_floor=replace(base_a.decode_floor, hard_floor_ms=2.0),
        bound_tpot_ms=2.0,
        envelope_tpot_ms=2.0,
        output_throughput_per_chip=500.0,
        est_interactivity_tok_s=5.0,
        slo_met=False,
        slo_verdict=SLO_VERDICT_UNDECIDED,
    )
    peer = replace(
        base_b,
        decode_floor=replace(base_b.decode_floor, hard_floor_ms=5.0),
        bound_tpot_ms=5.0,
        envelope_tpot_ms=5.0,
        output_throughput_per_chip=200.0,
        est_interactivity_tok_s=8.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    synth_plan = replace(
        mixed_plan,
        candidates=(one_inst, four_inst, peer),
        sort_by="throughput",
    )
    ref_text = format_parallelism(asdict(one_inst.decode_pool))
    synth_report = rf_pkg.reference_layout_report(synth_plan, ref_text, "")
    assert synth_report["point"] is not None
    assert synth_report["point"]["total_chips"] == one_inst.total_chips
    assert synth_report["candidates"] == _TOP_K_THREE
    assert synth_report["rank_by_tpot_bound"] == _RANK_THREE
    assert synth_report["rank_by_estimated_throughput"] == _RANK_THREE


def test_feasible_reference_layout_ranks_only_against_non_ruled_out_peers() -> None:
    """Feasible reference excludes ruled-out peers; ruled-out reference keeps all."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("ref-ruled-out-filter", concurrencies=(_CONCURRENCY_FOUR,))
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    by_label: dict[str, ParetoPoint] = {}
    for pt in base_plan.candidates:
        if pt.decode_floor is None:
            continue
        lbl = format_parallelism(asdict(pt.decode_pool))
        by_label.setdefault(lbl, pt)
    assert len(by_label) >= _MIN_SYNTH_CANDIDATES
    pt_ref, pt_slower_ok, pt_ruled_out = list(by_label.values())[:3]
    assert pt_ref.decode_floor is not None
    assert pt_slower_ok.decode_floor is not None
    assert pt_ruled_out.decode_floor is not None

    ref_cand = replace(
        pt_ref,
        decode_floor=replace(pt_ref.decode_floor, hard_floor_ms=5.0),
        bound_tpot_ms=5.0,
        envelope_tpot_ms=5.0,
        output_throughput_per_chip=150.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    slower_ok_cand = replace(
        pt_slower_ok,
        decode_floor=replace(pt_slower_ok.decode_floor, hard_floor_ms=8.0),
        bound_tpot_ms=8.0,
        envelope_tpot_ms=8.0,
        output_throughput_per_chip=100.0,
        slo_met=True,
        slo_verdict="estimate_meets",
    )
    ruled_out_cand = replace(
        pt_ruled_out,
        decode_floor=replace(pt_ruled_out.decode_floor, hard_floor_ms=2.0),
        bound_tpot_ms=2.0,
        envelope_tpot_ms=2.0,
        output_throughput_per_chip=400.0,
        slo_met=False,
        slo_verdict=SLO_VERDICT_RULED_OUT,
    )
    plan = replace(
        base_plan,
        candidates=(ref_cand, slower_ok_cand, ruled_out_cand),
    )

    feasible_report = rf_pkg.reference_layout_report(
        plan, format_parallelism(asdict(ref_cand.decode_pool)), ""
    )
    assert feasible_report["found"] is True
    assert feasible_report["ruled_out"] is False
    assert feasible_report["candidates"] == _RANK_TWO
    assert feasible_report["rank_by_tpot_bound"] == 1
    assert feasible_report["rank_by_estimated_throughput"] == 1

    ruled_report = rf_pkg.reference_layout_report(
        plan, format_parallelism(asdict(ruled_out_cand.decode_pool)), ""
    )
    assert ruled_report["found"] is True
    assert ruled_report["ruled_out"] is True
    assert ruled_report["candidates"] == _RANK_THREE
    assert ruled_report["rank_by_tpot_bound"] == 1
    assert ruled_report["rank_by_estimated_throughput"] == 1


def test_provenance_records_aux_dtype_override(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit --aux-dtype override sets w_aux_source='flag' and provenance entry."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    parser = cli.build_parser()
    args = parser.parse_args(["solve", "--config", str(cfg_path), "--aux-dtype", "fp8"])
    resolved = cli.resolve_dtypes_from_args(args, config, chip=CHIPS["tpu7x"])
    assert resolved.w_aux_dtype == "fp8"
    assert resolved.w_aux_source == "flag"

    rc = cli.main(
        [
            "solve",
            "--no-crossover",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--aux-dtype",
            "fp8",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    supplied = {row["name"]: row for row in payload["provenance"]["supplied_values"]}
    assert "aux_dtype" in supplied
    assert supplied["aux_dtype"] == {
        "name": "aux_dtype",
        "flag": "--aux-dtype",
        "kind": "constraint",
        "value": "fp8",
        "unit": "dtype",
    }


def test_concurrency_top_k_assigns_frontier_roles_when_all_surviving_are_undecided(
    # Wrap parameter list so signature stays <= 88 columns.
) -> None:
    """Assign frontier roles in concurrency top_k when only undecided points survive."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="conc-topk-undecided",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(8,),
    )
    base_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    by_layout: dict[tuple[object, ...], ParetoPoint] = {}
    for pt in base_plan.candidates:
        key = (
            pt.decode_pool.topology,
            pt.decode_pool.tp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.pp,
            pt.decode_pool.pcp,
            pt.decode_pool.kv_split,
        )
        by_layout.setdefault(key, pt)
    assert len(by_layout) >= _MIN_SYNTH_CANDIDATES + 1
    sample_pts = list(by_layout.values())[:4]
    undecided_cands = tuple(
        replace(pt, slo_met=False, slo_verdict=SLO_VERDICT_UNDECIDED)
        for pt in sample_pts[:3]
    )
    ruled_cand = replace(
        sample_pts[3], slo_met=False, slo_verdict=SLO_VERDICT_RULED_OUT
    )
    synth_plan = replace(
        base_plan,
        candidates=(*undecided_cands, ruled_cand),
        frontier=undecided_cands,
        recommended=undecided_cands[0],
    )
    payload = build_solve_payload(synth_plan, chip=chip, top_k=None)
    entries = payload["concurrency_top_k"]["8"]
    roles = [entry["frontier_role"] for entry in entries]
    assert "undecided" not in roles
    assert any(role.startswith("max_throughput") for role in roles)
    assert SLO_VERDICT_RULED_OUT in roles


def test_ceiling_rows_include_bound_ttft_and_slo_verdict() -> None:
    """CeilingRow carries bound_ttft_ms and 3-valued slo_verdict for every candidate."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="ceiling-verdict",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(8,),
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    assert len(plan.candidates) >= _MIN_SYNTH_CANDIDATES
    sample = plan.candidates[:_MIN_SYNTH_CANDIDATES]
    meets_pt = replace(sample[0], slo_met=True, slo_verdict=SLO_VERDICT_ESTIMATE_MEETS)
    undecided_pt = replace(sample[1], slo_met=False, slo_verdict=SLO_VERDICT_UNDECIDED)
    ruled_pt = replace(sample[2], slo_met=False, slo_verdict=SLO_VERDICT_RULED_OUT)
    synth = replace(plan, candidates=(meets_pt, undecided_pt, ruled_pt))
    rows = emit_ceiling_rows(synth)
    assert len(rows) == _MIN_SYNTH_CANDIDATES
    assert [row["slo_verdict"] for row in rows] == [
        SLO_VERDICT_ESTIMATE_MEETS,
        SLO_VERDICT_UNDECIDED,
        SLO_VERDICT_RULED_OUT,
    ]
    assert [row["bound_ttft_ms"] for row in rows] == [
        pytest.approx(pt.bound_ttft_ms, rel=1e-9) for pt in synth.candidates
    ]
    assert rows[1]["slo_met"] is False
    assert rows[2]["slo_met"] is False


def test_disagg_payload_omits_prefill_chunk_assumption() -> None:
    """Disagg assumptions omit mixed prefill_chunk_tokens while mixed keeps it."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario(
        name="assump-mode",
        isl=_SORT_SCENARIO_ISL,
        osl=_SORT_SCENARIO_OSL,
        concurrencies=(8,),
    )
    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    disagg_names = {
        item["name"]
        for item in build_solve_payload(disagg_plan, chip=chip)["solver_assumptions"]
    }
    mixed_names = {
        item["name"]
        for item in build_solve_payload(mixed_plan, chip=chip)["solver_assumptions"]
    }
    assert "prefill_chunk_tokens" not in disagg_names
    assert "prefill_chunk_tokens" in mixed_names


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
        rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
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


def test_pools_only_undecided_and_zero_decode_oom() -> None:
    """Check pools-only bound_families verdicts and real zero-decode OOM handling."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf_pkg.CHIPS["tpu7x"]
    scenario = rf_pkg.build_example_scenario(
        "coding-agent",
        overrides=rf_pkg.ScenarioOverrides(concurrencies=(128,), tpot_slo_ms=1.5),
    )
    plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(max_chips=4, include_pairs=False, compute_crossovers=False),
    )
    payload = rf_pkg.build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes)
    fams = payload["bound_families_by_concurrency"].get("128", [])
    dec_not_ruled = [
        f
        for f in fams
        if f.get("min_bound_tpot_ms") is not None and f.get("any_not_ruled_out")
    ]
    assert dec_not_ruled

    oom_scenario = make_scenario(
        "emit-zero-dec", isl=8192, osl=1024, concurrencies=(1,)
    )
    oom_plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        oom_scenario,
        rf_pkg.SolveOptions(
            mode="disagg",
            max_chips=8,
            include_pairs=False,
            hbm_utilization=0.40,
            prefill_topology="2x2x2",
            decode_topology="2x2x1",
            compute_crossovers=False,
        ),
    )
    assert oom_plan.prefill_pools
    assert not oom_plan.decode_pools
    oom_payload = rf_pkg.build_solve_payload(oom_plan, chip=chip, dtypes=bundle.dtypes)
    assert oom_payload["decode_pools"] == ()
    assert oom_payload["recommended"] is None


def test_concurrency_top_k_undecided_margin_vs_rank1() -> None:
    """Check concurrency_top_k margin_vs_rank1_pct on genuine undecided rows."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf_pkg.CHIPS["tpu7x"]
    scenario = rf_pkg.build_example_scenario(
        "coding-agent",
        overrides=rf_pkg.ScenarioOverrides(concurrencies=(1, 16, 128), tpot_slo_ms=2.5),
    )
    plan = rf_pkg.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf_pkg.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    assert any(
        rf_pkg.schema.effective_slo_verdict(pt) == SLO_VERDICT_UNDECIDED
        for pt in plan.candidates
    )
    payload = rf_pkg.build_solve_payload(
        plan, chip=chip, dtypes=bundle.dtypes, top_k=None
    )
    checked_undecided = 0
    for entries in payload["concurrency_top_k"].values():
        if not entries:
            continue
        r1 = float(entries[0]["point"]["output_throughput_per_chip"])
        for entry in entries[1:]:
            if entry["frontier_role"] != "undecided":
                continue
            val = float(entry["point"]["output_throughput_per_chip"])
            if abs(val - r1) > 1.0:
                expected_pct = round(((val - r1) / r1) * 100.0, 2)
                assert entry["margin_vs_rank1_pct"] == pytest.approx(
                    expected_pct, abs=1e-9
                )
                checked_undecided += 1
    assert checked_undecided > 0


def test_ceiling_row_and_pool_label_include_residual_and_moe_dispatch() -> None:
    """Verify CeilingRow and CLI pool labels expose residual mode and moe_dispatch."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = rf_pkg.build_example_scenario(
        "chat-8k1k", overrides=rf_pkg.ScenarioOverrides(concurrencies=(16,))
    )
    mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    rows = emit_ceiling_rows(mixed_plan)
    assert rows
    assert len(rows) == len(mixed_plan.candidates)
    for pt, row in zip(mixed_plan.candidates, rows):
        assert row["decode_residual"] == pt.decode_pool.residual
        assert row["decode_moe_dispatch"] == pt.decode_pool.moe_dispatch
        assert row["prefill_residual"] is None
        assert row["prefill_moe_dispatch"] is None
    sp_points = [pt for pt in mixed_plan.candidates if pt.decode_pool.residual == "sp"]
    rep_points = [
        pt for pt in mixed_plan.candidates if pt.decode_pool.residual == "replicated"
    ]
    assert sp_points
    assert rep_points
    assert _format_point_pools_label(sp_points[0]).endswith(" SP")
    assert not _format_point_pools_label(rep_points[0]).endswith(" SP")

    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(TOPOLOGIES["2x2x1"], max_chips=8, compute_crossovers=False),
    )
    disagg_rows = emit_ceiling_rows(disagg_plan)
    assert disagg_rows
    for pt, row in zip(disagg_plan.candidates, disagg_rows):
        assert pt.prefill_pool is not None
        assert row["decode_residual"] == pt.decode_pool.residual
        assert row["decode_moe_dispatch"] == pt.decode_pool.moe_dispatch
        assert row["prefill_residual"] == pt.prefill_pool.residual
        assert row["prefill_moe_dispatch"] == pt.prefill_pool.moe_dispatch


def _assert_no_private_hash_key(obj: object) -> None:
    """Recursively verify no serialized dict contains a '_hash' key."""
    if isinstance(obj, dict):
        assert "_hash" not in obj
        for val in obj.values():
            _assert_no_private_hash_key(val)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_private_hash_key(item)


def test_cached_hash_absent_from_serialized_payloads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify cached _hash never leaks and JSON output stays seed-deterministic."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=4, dp=2, ep=8, moe="ep")
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    for dc_obj in (bundle.geometry, parallel, topo, chip, shape):
        assert "_hash" not in dataclass_to_dict(dc_obj)

    scenario = rf_pkg.build_example_scenario(
        "chat-8k1k", overrides=rf_pkg.ScenarioOverrides(concurrencies=(16,))
    )
    solved = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    payload = build_solve_payload(solved, chip=chip, dtypes=bundle.dtypes, top_k=2)
    assert "_hash" not in payload["chip_spec"]
    _assert_no_private_hash_key(payload)

    fixture_path = str(
        Path(__file__).resolve().parent / "fixtures" / "qwen3_5_397b_fp8.json"
    )
    assert cli.main(["plan", "--config", fixture_path, "--tp", "4", "--json"]) == 0
    plan_json = json.loads(capsys.readouterr().out)
    _assert_no_private_hash_key(plan_json)
    assert cli.main(["explain", "--config", fixture_path, "--tp", "4", "--json"]) == 0
    explain_json = json.loads(capsys.readouterr().out)
    _assert_no_private_hash_key(explain_json)

    repo_root = Path(__file__).resolve().parents[2]
    outputs: list[str] = []
    for seed in ("1", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        env["JAX_PLATFORMS"] = "cpu"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{repo_root / 'src'}{os.pathsep}{repo_root}"
        bin_dir = str(Path(sys.executable).parent)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        proc = subprocess.run(
            [
                "/usr/bin/env",
                "python3",
                "-c",
                (
                    "from tests.roofline.conftest import load_locked_bundle; "
                    "from vllm_torchtpu.roofline import CHIPS, SolveOptions, "
                    "build_example_scenario, build_solve_payload, format_solve_json, "
                    "solve_serving_plan; "
                    "b = load_locked_bundle('qwen3_5_397b_fp8.json'); "
                    "c = CHIPS['tpu7x']; "
                    "sc = build_example_scenario('chat-8k1k'); "
                    "p = solve_serving_plan(b.geometry, b.dtypes, c, sc, "
                    "SolveOptions(mode='mixed', max_chips=4, "
                    "compute_crossovers=False)); "
                    "print(format_solve_json(build_solve_payload("
                    "p, chip=c, dtypes=b.dtypes, top_k=2)))"
                ),
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout)
        _assert_no_private_hash_key(json.loads(proc.stdout))
    assert outputs[0] == outputs[1]


def test_render_docs_tables_spaces_instance_prefix() -> None:
    """Verify rendered docs table separates instance multiplier from topology name."""
    rendered = render_docs_tables.render_doc_tables()
    assert "`1x 2x2x1 (" in rendered
    assert "`1x2x2x1 (" not in rendered


def test_ceiling_row_and_pool_label_include_uneven_pp_layer_partition() -> None:
    """Verify CeilingRow and CLI pool labels expose uneven pp_layer_partition."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = rf_pkg.build_example_scenario(
        "chat-8k1k", overrides=rf_pkg.ScenarioOverrides(concurrencies=(16,))
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    pp2_pt = next(pt for pt in plan.candidates if pt.decode_pool.pp == _PP_TWO)
    uneven_part = (32, 28)
    even_part = (30, 30)
    uneven_pt = replace(
        pp2_pt,
        decode_pool=replace(pp2_pt.decode_pool, pp_layer_partition=uneven_part),
    )
    even_pt = replace(
        pp2_pt,
        decode_pool=replace(pp2_pt.decode_pool, pp_layer_partition=even_part),
    )
    uneven_plan = replace(plan, candidates=(uneven_pt, even_pt))
    rows = emit_ceiling_rows(uneven_plan)
    assert rows[0]["decode_pp_layer_partition"] == uneven_part
    assert rows[0]["prefill_pp_layer_partition"] is None
    assert "32+28" in _format_point_pools_label(uneven_pt)
    assert "30+30" not in _format_point_pools_label(even_pt)


def test_reference_layout_report_exposes_ordered_family_peer() -> None:
    """Verify reference_layout_report sets family_in_ordered_top_k and peer."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = make_scenario("ordered-peer-report", concurrencies=(_CONCURRENCY_FOUR,))
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=_BUDGET_EIGHT_CHIPS, compute_crossovers=False),
    )
    assert plan.recommended is not None
    assert plan.recommended.decode_pool.instances == 1
    rec_label = format_parallelism(asdict(plan.recommended.decode_pool))
    report = rf_pkg.reference_layout_report(plan, rec_label, "", top_k=_TOP_K_THREE)
    assert report["found"] is True
    assert report["family_in_ordered_top_k"] is True
    assert isinstance(report["ordered_family_peer"], str)
    assert rec_label in report["ordered_family_peer"]
    rec = plan.recommended
    assert rec.prefill_pool is None
    assert report["slo_verdict"] == effective_slo_verdict(rec)
    assert report["bound_tpot_ms"] == pytest.approx(rec.bound_tpot_ms)
    assert report["bound_ttft_ms"] == pytest.approx(rec.bound_ttft_ms)
    assert report["floor_throughput_per_chip"] == pytest.approx(
        rec.floor_throughput_per_chip
    )
    assert report["hbm_used_gb"] == pytest.approx(rec.decode_pool.hbm_used_gb)
    assert report["min_decode_seqs"] == rec.min_decode_seqs

    disagg_scen = make_scenario(
        "ordered-peer-disagg-hbm", isl=8192, osl=256, concurrencies=(8,)
    )
    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        disagg_scen,
        disagg_opts(
            TOPOLOGIES["2x2x1"],
            max_chips=_BUDGET_EIGHT_CHIPS,
            compute_crossovers=False,
        ),
    )
    all_disagg = (*disagg_plan.candidates, *disagg_plan.ruled_out_candidates)
    first_prefill_heavy = next(
        pt
        for pt in disagg_plan.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.hbm_used_gb > pt.decode_pool.hbm_used_gb
    )
    assert first_prefill_heavy.prefill_pool is not None
    pref_spec = (
        f"{first_prefill_heavy.prefill_pool.instances}x "
        f"{first_prefill_heavy.prefill_pool.topology} "
        f"{format_parallelism(asdict(first_prefill_heavy.prefill_pool))}"
    )
    dec_spec = (
        f"{first_prefill_heavy.decode_pool.instances}x "
        f"{first_prefill_heavy.decode_pool.topology} "
        f"{format_parallelism(asdict(first_prefill_heavy.decode_pool))}"
    )
    disagg_layout = f"P: {pref_spec} / D: {dec_spec}"
    parsed_disagg, parsed_topos = parse_layout_specs(disagg_layout)
    disagg_pt = min(
        (
            pt
            for pt in all_disagg
            if candidate_matches_layout(pt, parsed_disagg, parsed_topos)
        ),
        key=lambda pt: candidate_sort_key(pt, disagg_plan.sort_by),
    )
    assert disagg_pt.prefill_pool is not None
    assert disagg_pt.prefill_pool.hbm_used_gb > disagg_pt.decode_pool.hbm_used_gb
    disagg_rep = rf_pkg.reference_layout_report(
        disagg_plan, disagg_layout, "", top_k=_TOP_K_THREE
    )
    assert disagg_rep["found"] is True
    assert disagg_rep["slo_verdict"] == effective_slo_verdict(disagg_pt)
    assert disagg_rep["bound_tpot_ms"] == pytest.approx(disagg_pt.bound_tpot_ms)
    assert disagg_rep["bound_ttft_ms"] == pytest.approx(disagg_pt.bound_ttft_ms)
    assert disagg_rep["floor_throughput_per_chip"] == pytest.approx(
        disagg_pt.floor_throughput_per_chip
    )
    assert disagg_rep["hbm_used_gb"] == pytest.approx(
        disagg_pt.prefill_pool.hbm_used_gb
    )
    assert disagg_rep["min_decode_seqs"] == disagg_pt.min_decode_seqs


def test_emit_payload_includes_crossover_fields() -> None:
    """Verify build_solve_payload preserves winner range and crossover hit rate."""
    chip = CHIPS["tpu7x"]
    scen = make_scenario(
        "emit-crossover-fields",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        concurrencies=(16,),
        kv_working_set_turns=4.0,
    )
    bundle, plan = eval_locked_plan(
        "qwen3_5_397b_fp8.json",
        scen,
        mixed_opts((TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]), max_chips=8),
    )
    assert plan.winner_prefix_hit_range is not None
    payload = build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes)
    expected_range = [float(x) for x in plan.winner_prefix_hit_range]
    assert list(payload["winner_prefix_hit_range"]) == expected_range
    assert payload["prefix_hit_crossover_rate"] == plan.prefix_hit_crossover_rate
    json_payload = json.loads(format_solve_json(payload))
    assert json_payload["winner_prefix_hit_range"] == expected_range
    assert json_payload["prefix_hit_crossover_rate"] == plan.prefix_hit_crossover_rate


def test_dataclass_to_dict_caches_frozen_primitive_tuples_and_skips_mutable() -> None:
    """Leaf tuple caching speeds up frozen pools while keeping mutable safety."""
    pool = PoolMeshPlan(
        role="decode",
        instances=1,
        topology="2x2x1",
        chips_per_instance=4,
        tp=4,
        dp=1,
        ep=1,
        pp=2,
        pcp=1,
        kv_split=1,
        mesh_axes=(2, 2, 1, 1),
        hbm_used_gb=32.0,
        hbm_limit_gb=128.0,
        pp_layer_partition=(16, 16),
    )
    dc_cache: dict[int, dict[str, object]] = {}
    first = dataclass_to_dict(pool, cache=dc_cache)
    assert id(pool) in dc_cache
    assert first == asdict(pool)
    mutated_tp = 999
    first["tp"] = mutated_tp
    second = dataclass_to_dict(pool, cache=dc_cache)
    assert second == asdict(pool)
    assert second["tp"] == pool.tp

    @dataclass
    class _MutableBox:
        """Mutable dataclass used to verify non-frozen cache bypass."""

        value: int
        items: tuple[int, ...]

    initial_val, updated_val, pair_items = 3, 7, (1, 2)
    box = _MutableBox(value=initial_val, items=pair_items)
    assert dataclass_to_dict(box, cache=dc_cache) == {
        "value": initial_val,
        "items": pair_items,
    }
    assert id(box) not in dc_cache
    box.value = updated_val
    assert dataclass_to_dict(box, cache=dc_cache) == {
        "value": updated_val,
        "items": pair_items,
    }

    bundle, solved = eval_locked_plan(
        "qwen3_5_397b_fp8.json",
        make_scenario("dc-cache-parity", concurrencies=(1, 16)),
        mixed_opts(max_chips=8, compute_crossovers=False),
    )
    payload = build_solve_payload(
        solved, chip=CHIPS["tpu7x"], dtypes=bundle.dtypes, top_k=2
    )
    assert payload[
        "bound_families_by_concurrency"
    ] == rf_pkg.build_bound_families_by_concurrency(solved)
