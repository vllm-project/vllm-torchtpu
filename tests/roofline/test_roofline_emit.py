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
"""CPU unit tests for physics-only ceiling curve export and launch-free CLI."""

from __future__ import annotations

import json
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
    SolveOptions,
    cli,
    emit_ceiling_rows,
    solve_serving_plan,
)
from vllm_torchtpu.roofline.constants import (
    CHIP_SPEC_SCHEMA,
    NO_FEASIBLE_LAYOUT_WARNING,
)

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
)
_USAGE_EXIT_CODE: int = 2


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
    """Enforce --max-chips requirement when --max-instances is used without --pairs."""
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
    assert "--max-chips is required" in capsys.readouterr().err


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
            tput_group[0]["token_throughput_per_chip"]
            >= tput_group[1]["token_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            >= inter_group[1]["est_interactivity_tok_s"]
        )
        assert (
            tput_group[0]["token_throughput_per_chip"]
            > inter_group[0]["token_throughput_per_chip"]
        )
        assert (
            inter_group[0]["est_interactivity_tok_s"]
            > tput_group[0]["est_interactivity_tok_s"]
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
