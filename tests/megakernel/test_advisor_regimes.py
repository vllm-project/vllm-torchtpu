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
"""Unit tests for megakernel advisor regime sweeps, plain-text formatting, and CLI."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import re
import runpy
import sys
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

import pytest

from tests.megakernel.advisor_test_helpers import (
    build_engram_host_table,
    build_host_table_profile,
    find_regime_by_label_prefix,
    load_hf_snapshot,
    load_hf_snapshot_config,
)
from tests.megakernel.test_advisor_bounds import iter_case_grid
from tests.megakernel.test_advisor_serving_sanity import (
    MAX_SHOWN_VIOLATIONS,
    MOE_SETTINGS,
    PRESET_SLUGS,
    _apply_moe_setting,
    _check_scope_envelope_invariants,
    _check_verdict_and_core_invariants,
)
from vllm_torchtpu import megakernel as mk
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    cli,
    constants,
    models,
    regimes,
    roofline,
    specs,
    text_format,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.chips import resolve_chip_spec
from vllm_torchtpu.megakernel.advisor.regimes import (
    _build_disagg_handoff,
    _build_reference_workloads,
    _EvalTarget,
    _SearchEvalOpts,
    _select_layouts_for_target,
    _with_preset_prefill_tagged,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError

KERNEL_NAME_DENYLIST = re.compile(
    r"gmm|ragged_dot|megablox|sparsecore|mxu|tensorcore|vpu|\bllo\b", re.IGNORECASE
)
TEST_ROW_LIMIT = 80
EXPECTED_DEFAULT_REGIMES = 12


def _regime(
    profile_or_slug: advisor.ModelProfile | str,
    prefix: str,
    options: advisor.RegimeSweepOptions | None = None,
) -> advisor.RegimeEntry:
    """Return the regime row whose label starts with `prefix`."""
    sweep = advisor.advise_regimes(profile_or_slug, "tpu7x", options=options)
    return next(entry for entry in sweep.regimes if entry.label.startswith(prefix))


def _assert_core_readiness_entry(
    entry: advisor.RegimeEntry,
    *,
    recommended_scope: advisor.FusionScope,
    core_support: str,
    core_ready: bool,
    core_ready_scope: advisor.FusionScope,
) -> None:
    """Assert physics recommendation and core readiness fields on one RegimeEntry."""
    assert entry.recommended_scope == recommended_scope
    assert entry.core_support == core_support
    assert entry.core_ready is core_ready
    assert entry.core_ready_scope == core_ready_scope


def _assert_qwen_auto_sweeps() -> tuple[
    dict[str, advisor.RegimeEntry],
    advisor.AdvisorSweepReport,
    advisor.AdvisorSweepReport,
]:
    """Assert Qwen3.5 fp32 vs default bf16 auto-parallelism 12-regime sweeps."""
    qwen_fp32 = advisor.resolve_model_profile("qwen3.5-397b", state_dtype="fp32")
    sweep_fp32 = advisor.advise_regimes(
        qwen_fp32,
        "tpu7x",
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    assert sweep_fp32.parallelism.auto_selected is True
    assert (sweep_fp32.parallelism.tp, sweep_fp32.parallelism.ep) == (8, 8)
    assert "2x2x1" in sweep_fp32.parallelism.topology
    assert len(sweep_fp32.regimes) == EXPECTED_DEFAULT_REGIMES
    fp32_by_label = {entry.label: entry for entry in sweep_fp32.regimes}
    fp32_small = fp32_by_label["Decode Small (B=4, T=1, 4K)"]
    _assert_core_readiness_entry(
        fp32_small,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert "kv_or_state_dtype_not_in_core" in fp32_small.core_blockers
    assert "hypothetical_best" not in fp32_small.to_dict()
    fp32_whole_scope = next(
        scope_dict
        for scope_dict in fp32_small.scopes
        if scope_dict["scope"] == "whole_step"
    )
    assert fp32_whole_scope["support"] == "outside_core_limits"
    whole_blockers = cast("list[str] | tuple[str, ...]", fp32_whole_scope["blockers"])
    assert "kv_or_state_dtype_not_in_core" in whole_blockers

    qwen_bf16 = advisor.resolve_model_profile("qwen3.5-397b")
    assert qwen_bf16.state_dtype == "bf16"
    sweep_bf16 = advisor.advise_regimes(
        qwen_bf16,
        "tpu7x",
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    return fp32_by_label, sweep_fp32, sweep_bf16


def _assert_qwen_bf16_regimes(bf16_by_label: Mapping[str, advisor.RegimeEntry]) -> None:
    """Assert default bf16 Qwen3.5 regime scopes, core readiness, and MoE modes."""
    bf16_small = bf16_by_label["Decode Small (B=4, T=1, 4K)"]
    _assert_core_readiness_entry(
        bf16_small,
        recommended_scope="whole_step",
        core_support="within_core_limits",
        core_ready=True,
        core_ready_scope="whole_step",
    )
    assert bf16_small.core_blockers == ()
    assert bf16_small.recommended_moe_mode == "masked_on_chip"

    bf16_high = bf16_by_label["Decode High (B=64, T=1, 32K)"]
    _assert_core_readiness_entry(
        bf16_high,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert "row_limit_not_stated" in bf16_high.core_blockers
    assert bf16_high.recommended_moe_mode == "grouped_on_chip"

    bf16_chunked = bf16_by_label["Chunked Prefill (B=1, T=256)"]
    _assert_core_readiness_entry(
        bf16_chunked,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert bf16_chunked.recommended_moe_mode == "grouped_on_chip"

    bf16_long = bf16_by_label["Long Prefill (B=1, T=4096)"]
    _assert_core_readiness_entry(
        bf16_long,
        recommended_scope="per_op",
        core_support="baseline",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert bf16_long.recommended_moe_mode == "grouped_in_hbm"


def test_bare_minimum_auto_parallelism_and_regime_table() -> None:
    """Verify auto-parallelism 12-regime sweep, state_dtype core gate, and table."""
    fp32_by_label, sweep_fp32, sweep_bf16 = _assert_qwen_auto_sweeps()
    _assert_qwen_bf16_regimes({entry.label: entry for entry in sweep_bf16.regimes})

    sweep_dcp = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(dcp=4, pcp=2),
    )
    assert (sweep_dcp.parallelism.dcp, sweep_dcp.parallelism.pcp) == (4, 2)
    dcp_by_label = {entry.label: entry for entry in sweep_dcp.regimes}
    assert (
        dcp_by_label["Long Prefill (B=1, T=4096)"].active_tokens
        == fp32_by_label["Long Prefill (B=1, T=4096)"].active_tokens // 2
    )

    sweep_k3 = advisor.advise_regimes("kimi-k3", "tpu7x")
    assert (sweep_k3.parallelism.tp, sweep_k3.parallelism.ep) == (32, 32)
    assert "2x2x4" in sweep_k3.parallelism.topology
    k3_small = sweep_k3.regimes[0]
    _assert_core_readiness_entry(
        k3_small,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert "kv_or_state_dtype_not_in_core" in k3_small.core_blockers
    k3_by_label = {entry.label: entry for entry in sweep_k3.regimes}
    _assert_core_readiness_entry(
        k3_by_label["Preset Prefill Window (W=2048)"],
        recommended_scope="layer_group",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    _assert_core_readiness_entry(
        sweep_k3.regimes[-1],
        recommended_scope="per_op",
        core_support="baseline",
        core_ready=False,
        core_ready_scope="per_op",
    )

    table_text = advisor.format_regime_table(sweep_bf16)
    for marker in (
        "Decode Small (B=4, T=1, 4K)",
        "Core Support",
        "Core-Ready",
        "Core Blockers",
        "within_core_limits",
        "Scope (where the kernel boundary falls):",
        "Tailoring Guide:",
        "Derated Achievable",
    ):
        assert marker in table_text

    fp32_table_text = advisor.format_regime_table(sweep_fp32)
    assert "outside_core_limits" in fp32_table_text
    assert "kv_or_state_dtype_not_in_core" in fp32_table_text


@pytest.mark.parametrize(
    ("extra_args", "expected_match"),
    [
        pytest.param(
            ["--prefix-hit-rate", "1.0"],
            r"--prefix-hit-rate out of bounds \[0\.0, 1\.0\)",
            id="prefix-hit-rate-one",
        ),
        pytest.param(
            ["--ep", "0"],
            r"--ep must be >= 1, got 0",
            id="ep-zero",
        ),
        pytest.param(
            ["--kv-split", "0"],
            r"--kv-split must be >= 1, got 0",
            id="kv-split-zero",
        ),
        pytest.param(
            ["--op-overhead-us", "-1.0"],
            r"--op-overhead-us out of bounds \[0\.0, inf\)",
            id="op-overhead-negative",
        ),
        pytest.param(
            ["--dma-buffers", "4"],
            r"--dma-buffers must be 2 or 3, got 4",
            id="dma-buffers-four",
        ),
        pytest.param(
            ["--vmem-budget-mib", "1.0"],
            r"--vmem-budget-mib out of bounds \[2\.0, inf\)",
            id="vmem-budget-below-min",
        ),
        pytest.param(
            ["--hbm-utilization-cap", "0.0"],
            r"--hbm-utilization-cap out of bounds \(0\.0, 1\.0\]",
            id="hbm-cap-zero",
        ),
        pytest.param(
            ["--hbm-utilization-cap", "1.2"],
            r"--hbm-utilization-cap out of bounds \(0\.0, 1\.0\]",
            id="hbm-cap-above-one",
        ),
        pytest.param(
            ["--layer-groups", ","],
            r"Invalid --layer-groups value",
            id="layer-groups-comma",
        ),
        pytest.param(
            ["--layer-groups", "8,,8"],
            r"Invalid --layer-groups value",
            id="layer-groups-empty-part",
        ),
    ],
)
def test_cli_parameterized_validation_errors(
    tmp_path: Path, extra_args: list[str], expected_match: str
) -> None:
    """Verify parameterized CLI validation boundaries raise `MegakernelConfigError`."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(load_hf_snapshot_config("qwen3.5-397b")), encoding="utf-8"
    )
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(["--config", str(config_file), *extra_args])


@pytest.mark.parametrize(
    ("argv", "expected_match"),
    [
        pytest.param(["--model", ""], r"--model must not be empty", id="model-empty"),
        pytest.param(
            ["--model", "   "], r"--model must not be empty", id="model-whitespace"
        ),
        pytest.param(
            ["--hf-repo", ""], r"--hf-repo must not be empty", id="hf-repo-empty"
        ),
        pytest.param(
            ["--list-models", "--json"],
            r"--list-models cannot be combined with --json",
            id="list-models-json",
        ),
        pytest.param(
            ["--list-models", "--unresolved"],
            r"--list-models cannot be combined with --unresolved",
            id="list-models-unresolved",
        ),
        pytest.param(
            ["--list-models", "--kv-dtype", "fp8"],
            r"--list-models cannot be combined with --kv-dtype",
            id="list-models-kv-dtype",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--regime-sweep", "--search-layer-groups"],
            r"--regime-sweep cannot be combined with --search-layer-groups",
            id="sweep-search-layer-groups",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--regime-sweep", "--explain"],
            r"--regime-sweep cannot be combined with --explain",
            id="sweep-explain",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--regime-sweep", "--batch", "4"],
            r"--regime-sweep cannot be combined with --batch",
            id="sweep-batch",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--phase", "prefill", "--decoding-seqs", "8"],
            r"not valid with --phase prefill",
            id="prefill-decoding-seqs",
        ),
        pytest.param(
            [
                "--model",
                "qwen3.5-397b",
                "--phase",
                "prefill",
                "--output-tok-s",
                "500.0",
                "--mean-tpot-ms",
                "10.0",
            ],
            r"not valid with --phase prefill",
            id="prefill-littles-law",
        ),
        pytest.param(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--batch",
                "4",
                "--decoding-seqs",
                "4",
            ],
            r"Specify at most one of --batch, --decoding-seqs",
            id="batch-and-decoding-seqs",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--output-tok-s", "500.0"],
            r"--output-tok-s and --mean-tpot-ms must be provided together",
            id="output-tok-s-only",
        ),
        pytest.param(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--output-tok-s",
                "-1.0",
                "--mean-tpot-ms",
                "10.0",
            ],
            r"--output-tok-s out of bounds \(0\.0, inf\)",
            id="output-tok-s-negative",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--decoding-seqs", "0"],
            r"--decoding-seqs must be >= 1, got 0",
            id="decoding-seqs-zero",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--host-head-us", "per_op=-5"],
            r"--host-head-us per_op must be finite >= 0",
            id="host-head-negative",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--host-head-us", "bad_key=10"],
            r"Invalid or duplicate --host-head-us key",
            id="host-head-bad-key",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--per-op-step-us", "0"],
            r"--per-op-step-us out of bounds \(0\.0, inf\)",
            id="per-op-step-zero",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--tp", "8", "--step-coverage", "1.2"],
            r"--step-coverage out of bounds \(0\.0, 1\.0\]",
            id="step-coverage-above-one",
        ),
    ],
)
def test_cli_rejects_empty_targets_and_incompatible_modes(
    argv: list[str], expected_match: str
) -> None:
    """Verify empty targets and incompatible CLI mode/flag combos fail closed."""
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(argv)


def test_cli_prefill_defaults_osl_zero_and_clean_arg_type_errors(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prefill defaults `--osl` to 0 and invalid numeric types name `int`."""
    captured_workloads: list[advisor.WorkloadSpec] = []
    orig_advise = cli.advise

    def _capture_advise(
        profile: advisor.ModelProfile | str | Mapping[str, object],
        workload: advisor.WorkloadSpec,
        chip: advisor.ChipSpec | str = constants.DEFAULT_CHIP,
        plan_error: str = "",
        measurements: specs.MeasurementsData
        | str
        | Path
        | Mapping[str, object]
        | None = None,
    ) -> advisor.AdvisorReport:
        """Record dispatched WorkloadSpec and forward to real `advise`."""
        captured_workloads.append(workload)
        return orig_advise(profile, workload, chip, plan_error, measurements)

    monkeypatch.setattr(cli, "advise", _capture_advise)
    assert (
        advisor.main(
            ["--model", "qwen3.5-397b", "--phase", "prefill", "--tp", "8", "--ep", "8"]
        )
        == 0
    )
    assert (
        advisor.main(
            ["--model", "qwen3.5-397b", "--phase", "decode", "--tp", "8", "--ep", "8"]
        )
        == 0
    )
    assert captured_workloads[0].osl == 0
    expected_decode_osl = 1024
    assert captured_workloads[1].osl == expected_decode_osl

    parser = advisor.build_parser()
    with pytest.raises(SystemExit, match=r"^2$"):
        parser.parse_args(["--model", "qwen3.5-397b", "--batch", "abc"])
    stderr_text = capsys.readouterr().err
    assert "invalid int value: 'abc'" in stderr_text
    assert "_MinIntArg(" not in stderr_text


def _assert_cli_core_json_fields(
    payload: Mapping[str, object],
    *,
    core_support: str,
    core_ready: bool,
    core_ready_scope: str,
    build_megakernel: bool,
) -> None:
    """Assert physics scope and core readiness fields on a CLI JSON payload."""
    assert payload["recommended_scope"] == "whole_step"
    assert payload["core_support"] == core_support
    assert payload["core_ready"] is core_ready
    assert payload["core_ready_scope"] == core_ready_scope
    assert payload["build_megakernel"] is build_megakernel
    assert "hypothetical_best" not in payload


def test_cli_json_and_plain_text_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI plain-text, JSON output, `--state-dtype`, and missing paths."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(load_hf_snapshot_config("qwen3.5-397b")), encoding="utf-8"
    )
    base_args = [
        "--config",
        str(config_file),
        "--chip",
        "tpu7x",
        "--tp",
        "8",
        "--ep",
        "8",
        "--json",
    ]
    assert advisor.main(base_args) == 0
    default_payload = json.loads(capsys.readouterr().out)
    _assert_cli_core_json_fields(
        default_payload,
        core_support="within_core_limits",
        core_ready=True,
        core_ready_scope="whole_step",
        build_megakernel=True,
    )
    assert default_payload["core_blockers"] == []

    assert advisor.main([*base_args, "--state-dtype", "fp32"]) == 0
    fp32_payload = json.loads(capsys.readouterr().out)
    _assert_cli_core_json_fields(
        fp32_payload,
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
        build_megakernel=True,
    )
    assert "kv_or_state_dtype_not_in_core" in fp32_payload["core_blockers"]

    assert advisor.main([*base_args, "--state-dtype", "bf16"]) == 0
    bf16_payload = json.loads(capsys.readouterr().out)
    _assert_cli_core_json_fields(
        bf16_payload,
        core_support="within_core_limits",
        core_ready=True,
        core_ready_scope="whole_step",
        build_megakernel=True,
    )
    assert bf16_payload["recommended_moe_mode"] == "masked_on_chip"
    assert bf16_payload["core_blockers"] == []
    assert bf16_payload["hbm_pool_overflow"] is False
    assert bf16_payload["vmem_budget_mib"] == advisor.fit_vmem_budget_bytes(
        chip_spec=resolve_chip_spec("tpu7x")
    ) / (1024 * 1024)

    rc_sweep = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--vmem-budget-mib",
            "60.0",
            "--dma-buffers",
            "2",
        ]
    )
    assert rc_sweep == 0
    sweep_stdout = capsys.readouterr().out
    assert "Decode Parallelism: TP8 x EP8 x DCP4" in sweep_stdout
    assert "limit=62.0 MiB, fit=60.0 MiB" in sweep_stdout

    sweep_json = tmp_path / "sweep.json"
    rc_sweep_json = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--json",
            str(sweep_json),
        ]
    )
    assert rc_sweep_json == 0
    sweep_payload = json.loads(sweep_json.read_text(encoding="utf-8"))
    assert sweep_payload["model"] == "qwen3.5-397b"
    assert len(sweep_payload["regimes"]) >= EXPECTED_DEFAULT_REGIMES
    for reg in sweep_payload["regimes"]:
        assert {"core_support", "core_blockers", "core_ready", "core_ready_scope"} <= (
            reg.keys()
        )

    assert (
        advisor.main(
            [
                "--model",
                "moonshotai/Kimi-K3",
                "--tp",
                "32",
                "--ep",
                "32",
                "--vmem-fit-headroom",
                "--no-vmem-alias",
            ]
        )
        == 0
    )
    assert "Model: kimi-k3" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "expected_match"),
    [
        pytest.param(
            ["--config", "{tmp_dir}/missing.json"],
            r"Missing config file:",
            id="missing-config-file",
        ),
        pytest.param(
            ["--model", "{tmp_dir}/missing_dir"],
            r"Unregistered model or missing config path:",
            id="missing-model-dir",
        ),
        pytest.param(
            ["--model", "org/unknown-preset"],
            r"Unregistered model or missing config path:",
            id="unknown-model-preset",
        ),
    ],
)
def test_cli_rejects_missing_configs_and_unknown_models(
    tmp_path: Path, argv: list[str], expected_match: str
) -> None:
    """Verify missing config paths and unregistered model identifiers fail closed."""
    resolved_argv = [token.format(tmp_dir=tmp_path) for token in argv]
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(resolved_argv)


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_text_reports_name_mechanisms_not_kernels(model_slug: str) -> None:
    """Verify plain-text regime and summary formatters name mechanisms only."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    dec_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    report = advisor.advise(
        model_slug,
        advisor.WorkloadSpec(
            phase="decode",
            batch=16 * dec_layout.dp,
            tp=dec_layout.tp,
            ep=dec_layout.ep,
            dp=dec_layout.dp,
            pp=dec_layout.pp,
            dcp=dec_layout.dcp,
            pcp=dec_layout.pcp,
        ),
        "tpu7x",
    )
    rendered = "\n".join(
        [
            advisor.format_regime_table(sweep, unresolved=True),
            advisor.format_advisor_summary(report, explain=True, unresolved=True),
            advisor.format_model_listing(),
        ]
    )
    assert KERNEL_NAME_DENYLIST.search(rendered) is None


def test_hbm_utilization_cap_default_and_cli_overflow(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--hbm-utilization-cap` defaults to 0.92 and separates OOM from cap."""
    parsed = advisor.build_parser().parse_args(["--model", "qwen3.5-397b"])
    assert parsed.hbm_utilization_cap == constants.HBM_UTILIZATION_CAP
    expected_cap = 0.92
    assert parsed.hbm_utilization_cap == expected_cap

    base_cmd = ["--model", "glm-5.2", "--tp", "16", "--ep", "16", "--batch", "16"]
    assert advisor.main([*base_cmd, "--json"]) == 0
    default_payload = json.loads(capsys.readouterr().out)
    assert default_payload["hbm_fits"] is True
    assert default_payload["hbm_pool_overflow"] is False

    assert advisor.main([*base_cmd, "--hbm-utilization-cap", "0.45", "--json"]) == 0
    capped_payload = json.loads(capsys.readouterr().out)
    assert capped_payload["hbm_fits"] is True
    assert capped_payload["hbm_pool_overflow"] is True

    assert advisor.main([*base_cmd, "--hbm-utilization-cap", "0.45"]) == 0
    summary_text = capsys.readouterr().out
    assert "hbm_pool_overflow=True" in summary_text
    assert "hbm_fits=True" in summary_text


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_every_output_number_has_provenance_tag(model_slug: str) -> None:
    """Verify every metric in single-point and sweep dicts carries a valid tag."""
    valid_tags = {"DERIVED", "ASSUMED", "MEASURED"}
    required_keys = (
        "fits_hbm",
        "tokens_per_core",
        "onchip_ceiling",
        "compute_bound_at",
        "step_floor_us",
        "throughput_tok_s_per_chip",
        "boundary_cost_us",
        "fusion_gain_max",
        "step_coverage",
        "expected_gain_max",
    )
    dec_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    report = advisor.advise(
        model_slug,
        advisor.WorkloadSpec(
            phase="decode",
            batch=16 * dec_layout.dp,
            tp=dec_layout.tp,
            ep=dec_layout.ep,
            dp=dec_layout.dp,
            pp=dec_layout.pp,
            dcp=dec_layout.dcp,
            pcp=dec_layout.pcp,
        ),
        "tpu7x",
    )
    metrics = report.to_dict()["metrics"]
    assert isinstance(metrics, dict)
    for key in required_keys:
        assert key in metrics
    for entry in metrics.values():
        assert entry["tag"] in valid_tags
        assert bool(entry["source"])
        assert bool(entry["unit"])
        band = entry["band"]
        assert band[0] <= band[1]

    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    raw_regimes = sweep.to_dict()["regimes"]
    assert isinstance(raw_regimes, list)
    for reg in raw_regimes:
        assert isinstance(reg, dict)
        reg_metrics = reg["metrics"]
        assert isinstance(reg_metrics, dict)
        for key in required_keys:
            assert key in reg_metrics
        for entry in reg_metrics.values():
            assert entry["tag"] in valid_tags
            assert entry["band"][0] <= entry["band"][1]


def test_single_layer_is_fused_layer_not_megakernel() -> None:
    """Verify one call per layer is reported as a fused layer, not a megakernel."""
    row = _regime("kimi-k3", "Decode Saturated")
    assert row.recommended_scope == "whole_step"
    assert row.verdict == "megakernel_likely"
    assert _regime("kimi-k3", "Preset Prefill Window (W=2048)").recommended_scope == (
        "layer_group"
    )
    assert _regime("qwen3.5-397b", "Chunked Prefill").verdict == "megakernel_likely"
    cross_slice = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=19200,
            tp=1,
            dp=256,
            ep=256,
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    assert cross_slice.recommended_scope == "single_layer"
    assert cross_slice.verdict == "fused_layer_likely"


def _throughput_rounding_abs_tol(expected_tok_s: float, step_bound_us: float) -> float:
    """Derive max absolute error from rounding throughput and `step_bound_us`."""
    half_ulp = 0.5 * 10 ** (-verdict.ROUND_US_DECIMALS)
    return half_ulp + expected_tok_s * (half_ulp / (step_bound_us - half_ulp))


def test_throughput_counts_all_window_tokens_per_physical_chip() -> None:
    """Verify tok/s/chip conserves DP * TP * PP * PCP / devices_per_chip."""
    row = _regime("kimi-k3", "Preset Prefill Window (W=2048)")
    expected = 2048 / 16 / (row.step_bound_us * 1e-6)
    got = float(row.metrics["throughput_tok_s_per_chip"]["value"])
    assert row.active_tokens == 2048 // 8
    assert got == pytest.approx(
        expected, abs=_throughput_rounding_abs_tol(expected, row.step_bound_us)
    )

    dec = _regime("kimi-k3", "Decode Small")
    expected_decode = 4 / 16 / (dec.step_bound_us * 1e-6)
    got_decode = float(dec.metrics["throughput_tok_s_per_chip"]["value"])
    assert got_decode == pytest.approx(
        expected_decode,
        abs=_throughput_rounding_abs_tol(expected_decode, dec.step_bound_us),
    )

    orth_report = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=2048, tp=8, ep=32, pcp=4),
        "tpu7x",
    )
    assert orth_report.active_tokens == 2048 // 4
    orth_rec = next(
        scope_est
        for scope_est in orth_report.scopes
        if scope_est.scope == orth_report.recommended_scope
    )
    expected_orth = 2048 / 16 / (orth_rec.step_bound_us * 1e-6)
    got_orth = float(orth_report.metrics["throughput_tok_s_per_chip"]["value"])
    assert got_orth == pytest.approx(
        expected_orth,
        abs=_throughput_rounding_abs_tol(expected_orth, orth_rec.step_bound_us),
    )


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_rationale_and_assumptions_across_sweeps(model_slug: str) -> None:
    """Verify runner-up margin formatting, coverage placement, and launch gaps."""
    row = _regime(model_slug, "Decode Small")
    assert row.step_upper_us > row.step_bound_us
    assert "vs runner-up " in row.rationale
    assert re.search(r"\+\d+\.\d us, \d+\.\d%\)", row.rationale)

    for reg in advisor.advise_regimes(model_slug, "tpu7x").regimes:
        assert "coverage_assumed" not in reg.flags
        assert "step_coverage" not in reg.verdict
        coverage_items = [
            item
            for item in reg.unresolved_assumptions
            if item["name"] == "step_coverage"
        ]
        assert all(item["affects"] == "gain" for item in coverage_items)

    dec_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    report = advisor.advise(
        model_slug,
        advisor.WorkloadSpec(
            phase="decode",
            batch=4 * dec_layout.dp,
            tp=dec_layout.tp,
            ep=dec_layout.ep,
            dp=dec_layout.dp,
            pp=dec_layout.pp,
            dcp=dec_layout.dcp,
            pcp=dec_layout.pcp,
        ),
        "tpu7x",
    )
    assert (
        specs.scalar_float(report.metrics["boundary_cost_us"]["value"], "boundary_cost")
        >= 0.0
    )
    assert report.metrics["launch_gap_us"]["tag"] == "ASSUMED"
    assert (
        specs.scalar_float(report.metrics["launch_gap_us"]["value"], "launch_gap") > 0.0
    )


def test_import_without_jax_and_torch() -> None:
    """Verify advisor is torch-free and restricts JAX to chip and bridge modules."""
    mk_init = Path(mk.__file__)
    adv_dir = mk_init.parent / "advisor"
    jax_allowed = frozenset({"chips.py", "spec_bridge.py"})
    for py_path in (mk_init, *sorted(adv_dir.glob("*.py"))):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        allow_jax = py_path.name in jax_allowed
        for ast_node in ast.walk(tree):
            if isinstance(ast_node, ast.Import):
                for alias in ast_node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root != "torch", f"Unexpected torch import in {py_path}"
                    if not allow_jax:
                        assert root != "jax", (
                            f"Unexpected jax import in non-bridge {py_path}"
                        )
            elif isinstance(ast_node, ast.ImportFrom) and ast_node.module:
                root = ast_node.module.split(".", 1)[0]
                assert root != "torch", f"Unexpected torch import in {py_path}"
                if not allow_jax:
                    assert root != "jax", (
                        f"Unexpected jax import in non-bridge {py_path}"
                    )


def test_tpu7x_topologies_start_at_2x2x1_and_tpu6e_alias() -> None:
    """Verify `TPU7X_TOPOLOGIES` starts at `2x2x1` (8 cores) and `tpu6e` resolves."""
    min_torus_cores = 8
    assert min(advisor.TPU7X_TOPOLOGIES) == min_torus_cores
    assert advisor.TPU7X_TOPOLOGIES[8].startswith("2x2x1")
    for sub_host in (1, 2, 4):
        assert sub_host not in advisor.TPU7X_TOPOLOGIES
    c6e = advisor.resolve_chip_spec("tpu6e")
    assert c6e.name == "v6e"
    assert min(c6e.topologies) == 1
    par = advisor.recommend_parallelism(
        advisor.resolve_model_profile("qwen3.5-397b"), "tpu7x"
    )
    assert par.tp * par.dp * par.pp >= min_torus_cores


def _assert_qwen_disagg_regimes() -> advisor.AdvisorSweepReport:
    """Assert Qwen3.5 default bf16 and explicit fp32 P/D and saturation handoffs."""
    q_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    q_by_lbl = {entry.label: entry for entry in q_sweep.regimes}
    q_sat = next(
        entry for entry in q_sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    q_dec_med = q_by_lbl["Decode Med (B=16, T=1, 4K)"]
    _assert_core_readiness_entry(
        q_dec_med,
        recommended_scope="whole_step",
        core_support="within_core_limits",
        core_ready=True,
        core_ready_scope="whole_step",
    )
    assert q_dec_med.core_blockers == ()
    q_dec_high = q_by_lbl["Decode High (B=64, T=1, 32K)"]
    _assert_core_readiness_entry(
        q_dec_high,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert q_dec_high.hbm_fits is True
    assert q_sat.layout == "TP2 x DP4 x EP8"
    assert q_sat.hbm_fits is True
    assert q_sat.hbm_pool_overflow is True
    assert q_sat.num_vmem_splits == 1
    _assert_core_readiness_entry(
        q_sat,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    q_prefill = q_by_lbl["Preset Prefill Window (W=2176)"]
    assert q_prefill.layout == "PP8"
    _assert_core_readiness_entry(
        q_prefill,
        recommended_scope="single_layer",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert "pipeline_parallel_not_in_core" in q_prefill.core_blockers
    assert q_sweep.disagg_handoff is not None
    assert q_sweep.disagg_handoff.dcn_provenance == "ASSUMED"
    default_dcn_bw_gbps = 100.0
    assert q_sweep.disagg_handoff.dcn_bw_gbps == default_dcn_bw_gbps
    assert q_sweep.disagg_handoff.dcn_bw_gbps_bracket == (50.0, 200.0)

    q_fp32_sweep = advisor.advise_regimes(
        advisor.resolve_model_profile("qwen3.5-397b", state_dtype="fp32"), "tpu7x"
    )
    q_fp32_med = {entry.label: entry for entry in q_fp32_sweep.regimes}[
        "Decode Med (B=16, T=1, 4K)"
    ]
    _assert_core_readiness_entry(
        q_fp32_med,
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert "kv_or_state_dtype_not_in_core" in q_fp32_med.core_blockers
    q_fp32_sat = next(
        entry
        for entry in q_fp32_sweep.regimes
        if entry.label.startswith("Decode Saturated")
    )
    assert q_fp32_sat.hbm_fits is False
    assert q_fp32_sat.recommended_scope == "per_op"
    assert "[PHYSICAL OOM]" in advisor.format_regime_table(q_fp32_sweep)
    return q_sweep


def test_pd_disagg_alignment_qwen35_kimi_k3_and_dcn_handoff(
    tmp_path: Path,
) -> None:
    """Verify Qwen3.5-397B, Kimi-K3, and Qwen physical OOM saturation handoffs."""
    _assert_qwen_disagg_regimes()

    k_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    k_by_lbl = {entry.label: entry for entry in k_sweep.regimes}
    _assert_core_readiness_entry(
        k_by_lbl["Decode Med (B=16, T=1, 4K)"],
        recommended_scope="whole_step",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert k_by_lbl["Preset Prefill Window (W=2048)"].layout == "TP4 x EP32 x PCP8"
    _assert_core_readiness_entry(
        k_by_lbl["Preset Prefill Window (W=2048)"],
        recommended_scope="layer_group",
        core_support="outside_core_limits",
        core_ready=False,
        core_ready_scope="per_op",
    )
    assert k_by_lbl["Preset Prefill Window (W=8192)"].recommended_scope == "per_op"

    measurements_file = tmp_path / "dcn_meas.json"
    measurements_file.write_text(
        json.dumps(
            {
                "schema": "advisor.measurements.v1",
                "source": {"kind": "xplane", "file": "dcn.xplane.pb"},
                "dcn_bw_gbps": 160.0,
            }
        ),
        encoding="utf-8",
    )
    q_meas = advisor.advise_regimes(
        "qwen3.5-397b", "tpu7x", measurements=measurements_file
    )
    assert q_meas.disagg_handoff is not None
    assert q_meas.disagg_handoff.dcn_provenance == "MEASURED"
    measured_dcn_bw_gbps = 160.0
    assert q_meas.disagg_handoff.dcn_bw_gbps == measured_dcn_bw_gbps


def test_glm52_regime_sweep_and_disagg_indexer_wire_bytes() -> None:
    """Verify GLM-5.2 regime sweep separates physics winners from core blockers."""
    glm_profile = advisor.resolve_model_profile("glm-5.2")
    sweep = advisor.advise_regimes(glm_profile, "tpu7x")
    assert all(
        entry.core_ready is False and entry.core_ready_scope == "per_op"
        for entry in sweep.regimes
    )
    assert any(
        entry.recommended_scope == "whole_step"
        and entry.core_support == "outside_core_limits"
        and "family_not_in_core" in entry.core_blockers
        for entry in sweep.regimes
    )
    assert sweep.disagg_handoff is not None
    # ISL=4096 wire payload: 78*4096*(512+64)*1 + 21*4096*(128+4) = 195.38 MB.
    expected_kv_wire_mb = 195.38
    assert sweep.disagg_handoff.kv_wire_mb == pytest.approx(
        expected_kv_wire_mb, abs=0.01
    )
    doubled = _build_disagg_handoff(
        glm_profile,
        resolve_chip_spec("tpu7x"),
        None,
        isl=2 * sweep.disagg_handoff.isl,
    )
    assert doubled is not None
    assert doubled.kv_wire_mb == pytest.approx(2.0 * expected_kv_wire_mb, abs=0.02)
    table_text = advisor.format_regime_table(sweep)
    assert "outside_core_limits" in table_text
    assert "family_not_in_core" in table_text
    assert (
        f"Disaggregated Prefill/Decode DCN Handoff (ISL={sweep.disagg_handoff.isl})"
        in table_text
    )
    assert KERNEL_NAME_DENYLIST.search(table_text) is None


def _hf_int_val(mapping: Mapping[str, object], key: str) -> int:
    """Return strict integer value for `key` from an HF JSON config mapping."""
    val = mapping[key]
    assert type(val) is int
    return val


def _sparse_disagg_kv_wire_from_hf(slug: str, seq_len: int) -> float:
    """Compute closed-form HF geometry KV+index wire bytes for sparse presets."""
    raw = load_hf_snapshot_config(slug)
    tc = specs.as_mapping(raw.get("text_config", raw))
    assert tc is not None
    fp8_bytes = constants.DTYPE_BYTES["fp8"]
    if slug == "qwen3.8-flash-next":
        # QSA: 12 full_attention layers * (2*2*256*1B KV + 1*128*4B FP32 idx / 4)
        #    = 13,824 B/tok (56.623104 MB at ISL=4096, 113.246208 MB at ISL=8192).
        layer_types = specs.as_sequence(tc["layer_types"])
        assert layer_types is not None
        attn_l = sum(1 for t in layer_types if t == "full_attention")
        kv_b = (
            2
            * _hf_int_val(tc, "num_key_value_heads")
            * _hf_int_val(tc, "head_dim")
            * fp8_bytes
        )
        idx_b = (
            _hf_int_val(tc, "indexer_kv_heads")
            * _hf_int_val(tc, "indexer_head_dim")
            * constants.FP32_BYTES
        ) / _hf_int_val(tc, "indexer_compress_ratio")
        return float(attn_l * seq_len * (kv_b + idx_b))
    if slug == "deepseek-v4.1-flash":
        # CSA+SWA: 40 SWA BF16 layers (min(seq_len, 128)*512*2B) + ring (3*2*512*4B)
        #        + 4 MQA KV owners (3 at ratio=2, 1 at ratio=1, 512+4B)
        #        + 8 index owners (3 at ratio=2, 5 at ratio=1, 128+4B)
        #        = 5,255,168 + 2,148*seq_len (14.053376 MB @ 4096, 22.851584 MB @ 8192).
        n_l = _hf_int_val(tc, "num_hidden_layers")
        hd, idim = _hf_int_val(tc, "head_dim"), _hf_int_val(tc, "index_head_dim")
        win = _hf_int_val(tc, "sliding_window")
        ratios = specs.int_tuple(tc["compress_ratios"], "compress_ratios")
        kv_srcs = specs.int_tuple(tc["kv_source_layer_ids"], "kv_source_layer_ids")
        idx_srcs = specs.int_tuple(
            tc["index_source_layer_ids"], "index_source_layer_ids"
        )
        swa_b = n_l * min(seq_len, win) * (hd * constants.BF16_BYTES)
        ring_b = sum(
            ratios[s] * hd * constants.FP32_BYTES for s in kv_srcs if ratios[s] > 1
        )
        kv_b = sum(
            (seq_len / ratios[s]) * (hd * fp8_bytes + constants.WORD_ALIGN_BYTES)
            for s in kv_srcs
        )
        idx_b = sum(
            (seq_len / ratios[s]) * (idim * fp8_bytes + constants.WORD_ALIGN_BYTES)
            for s in idx_srcs
        )
        return float(swa_b + ring_b + kv_b + idx_b)
    assert slug == "minimax-m3.1-flash"
    # MSA: 60 layers * (2*4*128*1B KV + 1*128*1B FP8 idx) = 69,120 B/tok
    #    = 283.115520 MB at ISL=4096, 566.231040 MB at ISL=8192.
    n_l = _hf_int_val(tc, "num_hidden_layers")
    sa = specs.as_mapping(tc["sparse_attention_config"])
    assert sa is not None
    kv_b = (
        2
        * _hf_int_val(tc, "num_key_value_heads")
        * _hf_int_val(tc, "head_dim")
        * fp8_bytes
    )
    idx_b = _hf_int_val(sa, "sparse_index_dim") * fp8_bytes
    return float(n_l * seq_len * (kv_b + idx_b))


def _expected_disagg_kv_wire(p: models.ModelProfile, seq_len: int) -> float:
    """Compute closed-form HF geometry KV, DSA, and sparse wire bytes for `seq_len`."""
    if p.sparse_attn is not None:
        return _sparse_disagg_kv_wire_from_hf(p.name, seq_len)
    kv_dt = constants.canonical_kv_dtype(p.kv_dtype)
    kv_elem, n_l = constants.DTYPE_BYTES[kv_dt], p.num_attention_layers
    kv_geom = (
        (p.kv_lora_rank + p.qk_rope_head_dim)
        if p.kv_lora_rank > 0
        else 2.0 * p.num_kv_heads * p.head_dim
    )
    exp_kv = n_l * seq_len * kv_geom * kv_elem * p.kv_compress_factor
    if p.num_indexer_layers > 0 and p.index_topk > 0:
        raw_i = p.index_head_dim + math.ceil(
            p.index_head_dim / constants.INDEXER_SCALE_BLOCK_SIZE
        )
        al_i = (
            (raw_i + constants.WORD_ALIGN_BYTES - 1) // constants.WORD_ALIGN_BYTES
        ) * constants.WORD_ALIGN_BYTES
        exp_kv += p.num_indexer_layers * seq_len * al_i
    return exp_kv


@pytest.mark.parametrize("preset_slug", sorted(models.MODEL_PRESETS))
def test_disagg_handoff_wire_payload_aligns_with_kv_and_dsa_terms(
    preset_slug: str,
) -> None:
    """Verify P/D handoff wire payload matches geometry-derived KV, DSA, and state."""
    p, isl = advisor.resolve_model_profile(preset_slug), constants.DEFAULT_PREFILL_ISL
    exp_kv, exp_kv_2x = (
        _expected_disagg_kv_wire(p, isl),
        _expected_disagg_kv_wire(p, 2 * isl),
    )
    sparse_expected_mb = {
        "qwen3.8-flash-next": (56.623104, 113.246208),
        "deepseek-v4.1-flash": (14.053376, 22.851584),
        "minimax-m3.1-flash": (283.115520, 566.231040),
    }
    zd = p.linear_value_heads * p.linear_value_dim
    ql = 2 * p.linear_key_heads * p.linear_key_dim + zd
    exp_st = p.num_linear_layers * (
        zd * p.linear_key_dim + ql * p.linear_conv_kernel
    ) * constants.DTYPE_BYTES[p.state_dtype.lower()] + sum(
        table.state_bytes_per_request for table in p.host_tables
    )

    sweep = advisor.advise_regimes(p, "tpu7x")
    h, tol, mb = sweep.disagg_handoff, 0.005, 1_000_000.0
    assert h is not None
    assert h.isl == isl
    assert (h.kv_wire_mb, h.state_wire_mb, h.total_wire_mb) == pytest.approx(
        (exp_kv / mb, exp_st / mb, (exp_kv + exp_st) / mb), abs=tol
    )
    assert (
        f"KV={h.kv_wire_mb:.2f} MB + state={h.state_wire_mb:.2f} MB"
        in advisor.format_regime_table(sweep)
    )
    sc = _build_disagg_handoff(p, resolve_chip_spec("tpu7x"), None, isl=2 * isl)
    assert sc.isl == 2 * isl
    assert (sc.kv_wire_mb, sc.state_wire_mb, sc.total_wire_mb) == pytest.approx(
        (exp_kv_2x / mb, exp_st / mb, (exp_kv_2x + exp_st) / mb), abs=tol
    )
    if preset_slug in sparse_expected_mb:
        exp_4k_mb, exp_8k_mb = sparse_expected_mb[preset_slug]
        assert h.kv_wire_mb == pytest.approx(exp_4k_mb, abs=0.01)
        assert sc.kv_wire_mb == pytest.approx(exp_8k_mb, abs=0.01)


@pytest.mark.parametrize(("page_size", "exp_slot"), [(16, 320.0), (64, 272.0)])
def test_disagg_handoff_turboquant_wire_depends_on_page_size(
    page_size: int, exp_slot: float
) -> None:
    """Verify turboquant_4bit_nc P/D handoff kv_wire_mb tracks kv_page_size."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b", kv_dtype="turboquant_4bit_nc")
    assert roofline.turboquant_slot_bytes(q35.head_dim, page_size) == pytest.approx(
        exp_slot
    )
    opts = advisor.RegimeSweepOptions(
        base_workload=specs.WorkloadSpec(kv_page_size=page_size)
    )
    handoff = advisor.advise_regimes(q35, "tpu7x", options=opts).disagg_handoff
    assert handoff is not None
    exp_mb = (
        q35.num_attention_layers
        * handoff.isl
        * q35.num_kv_heads
        * exp_slot
        / 1_000_000.0
    )
    assert handoff.kv_wire_mb == pytest.approx(exp_mb, abs=0.005)


def _assert_capped_crossover(
    qwen_bf16: advisor.ModelProfile, base_workload: advisor.WorkloadSpec, b_cross: int
) -> None:
    """Assert explicit `max_rows_per_call` vs VMEM cap crossover and core blockers."""
    at_capped = advisor.advise(
        qwen_bf16,
        dataclasses.replace(
            base_workload,
            batch=b_cross,
            max_rows_per_call=b_cross,
            batch_explicit=True,
        ),
        "tpu7x",
    )
    above_capped = advisor.advise(
        qwen_bf16,
        dataclasses.replace(
            base_workload,
            batch=b_cross + 1,
            max_rows_per_call=b_cross,
            batch_explicit=True,
        ),
        "tpu7x",
    )
    assert at_capped.recommended_scope == "whole_step"
    assert at_capped.core_support == "outside_core_limits"
    assert at_capped.core_ready is False
    assert at_capped.core_ready_scope == "per_op"
    assert "rows_exceed_core_max_batch_rows" in at_capped.core_blockers
    at_capped_whole = next(
        scope_est for scope_est in at_capped.scopes if scope_est.scope == "whole_step"
    )
    assert "rows_exceed_core_max_batch_rows" in at_capped_whole.blockers
    assert above_capped.recommended_scope == "whole_step"
    assert "microbatch_rerun" in above_capped.flags
    assert above_capped.core_support == "outside_core_limits"
    assert above_capped.core_ready is False
    assert above_capped.core_ready_scope == "per_op"
    assert "rows_exceed_core_max_batch_rows" in above_capped.core_blockers


def test_analytical_crossover_batch_flips_recommendation() -> None:
    """Derive exact VMEM batch crossover from physics and verify flip at `b + 1`."""
    qwen_bf16 = advisor.resolve_model_profile("qwen3.5-397b", state_dtype="bf16")
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=1,
        context=4096,
        tp=8,
        ep=8,
        dcp=4,
    )
    base_report = advisor.advise(qwen_bf16, base_workload, "tpu7x")
    base_whole_step = next(
        scope_est for scope_est in base_report.scopes if scope_est.scope == "whole_step"
    )
    b_cross = base_whole_step.max_vmem_tokens
    assert b_cross > 1

    at_cross = advisor.advise(
        qwen_bf16,
        dataclasses.replace(base_workload, batch=b_cross, batch_explicit=True),
        "tpu7x",
    )
    above_cross = advisor.advise(
        qwen_bf16,
        dataclasses.replace(base_workload, batch=b_cross + 1, batch_explicit=True),
        "tpu7x",
    )
    at_whole = next(
        scope_est for scope_est in at_cross.scopes if scope_est.scope == "whole_step"
    )
    above_whole = next(
        scope_est for scope_est in above_cross.scopes if scope_est.scope == "whole_step"
    )
    assert at_whole.num_vmem_splits == 1
    assert at_cross.recommended_scope == "whole_step"
    expected_split_passes = 2
    assert above_whole.num_vmem_splits == expected_split_passes
    assert above_cross.recommended_scope == "per_op"

    _assert_capped_crossover(qwen_bf16, base_workload, b_cross)

    small_vmem_mib = 8.0
    small_base = dataclasses.replace(base_workload, vmem_budget_mib=small_vmem_mib)
    small_report = advisor.advise(qwen_bf16, small_base, "tpu7x")
    small_cross = next(
        scope_est
        for scope_est in small_report.scopes
        if scope_est.scope == "whole_step"
    ).max_vmem_tokens
    assert 1 < small_cross <= constants.CORE_LIMITS.max_batch_rows
    at_small = advisor.advise(
        qwen_bf16,
        dataclasses.replace(
            small_base,
            batch=small_cross,
            max_rows_per_call=small_cross,
            batch_explicit=True,
        ),
        "tpu7x",
    )
    above_small = advisor.advise(
        qwen_bf16,
        dataclasses.replace(
            small_base,
            batch=small_cross + 1,
            max_rows_per_call=small_cross,
            batch_explicit=True,
        ),
        "tpu7x",
    )
    assert at_small.recommended_scope == "whole_step"
    assert at_small.core_support == "within_core_limits"
    assert at_small.core_ready is True
    assert at_small.core_ready_scope == "whole_step"
    assert above_small.recommended_scope == "per_op"


def test_advisor_cli_with_bundled_measurements(tmp_path: Path) -> None:
    """Verify CLI `estimate` with `--measurements bundled` and missing-chip error."""
    out_json = tmp_path / "bundled_out.json"
    base_argv = [
        "estimate",
        "--model",
        "qwen3.5-397b",
        "--phase",
        "decode",
        "--batch",
        "16",
        "--tp",
        "8",
        "--ep",
        "8",
        "--measurements",
        "bundled",
    ]
    exit_code = advisor.main([*base_argv, "--chip", "tpu7x", "--json", str(out_json)])
    assert exit_code == 0
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["confidence"] == "prior_only"
    assert payload["metrics"]["collective_latency_us"]["tag"] == "ASSUMED"
    assert payload["metrics"]["launch_gap_us"]["tag"] == "ASSUMED"

    with pytest.raises(MegakernelConfigError, match="bundled architectural priors"):
        advisor.main([*base_argv, "--chip", "tpu6e"])


def test_cli_invalid_sharding_exits_nonzero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify invalid sharding exits 2 on soft mismatches and raises on hard ones."""
    exit_code = advisor.main(
        ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--tp", "2"]
    )
    assert exit_code == constants.INVALID_CONFIG_EXIT_CODE
    out = capsys.readouterr().out
    assert "invalid_config(" in out

    rc_sweep = advisor.main(
        ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--tp", "2", "--regime-sweep"]
    )
    assert rc_sweep == constants.INVALID_CONFIG_EXIT_CODE
    sweep_out = capsys.readouterr().out
    assert "invalid_config(" in sweep_out

    rc_search = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--tp",
            "2",
            "--search-layer-groups",
            "--json",
        ]
    )
    assert rc_search == constants.INVALID_CONFIG_EXIT_CODE
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload["best"] is None

    for extra in ([], ["--regime-sweep"], ["--search-layer-groups"]):
        with pytest.raises(MegakernelConfigError, match="tp_not_power_of_two"):
            advisor.main(
                ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--tp", "7", *extra]
            )


def test_cli_prints_evidence_blockers_and_inputs(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify summary prints physics winner, Core Readiness, Evidence, and blockers."""
    glm_snapshot = load_hf_snapshot("glm-5.2")
    config_path = tmp_path / "glm_5_2_config.json"
    config_path.write_text(json.dumps(glm_snapshot["config"]), encoding="utf-8")
    exit_code = advisor.main(["--model", str(config_path), "--tp", "16", "--explain"])
    assert exit_code == 0
    out = capsys.readouterr().out
    for marker in (
        "Recommended: whole_step",
        (
            "Core Readiness: outside_core_limits "
            "(core_ready=False, core_ready_scope=per_op"
        ),
        "Evidence: outside_core_limits",
        "Blocked by:",
        "family_not_in_core",
        "Inputs:",
    ):
        assert marker in out


def test_cli_max_rows_per_call_prices_microbatches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--max-rows-per-call` caps multi-layer fused scopes in CLI and sweep."""
    base = ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--state-dtype", "bf16"]
    mesh = ["--tp", "8", "--dcp", "4", "--ep", "8"]
    verify = ["--phase", "verify", "--batch", "28", "--spec-tokens", "3", "--json"]
    limit = ["--max-rows-per-call", str(TEST_ROW_LIMIT)]
    assert advisor.main([*base, *mesh, *verify, *limit]) == 0
    split = json.loads(capsys.readouterr().out)
    whole = next(
        scope_dict
        for scope_dict in split["scopes"]
        if scope_dict["scope"] == "whole_step"
    )
    assert whole["max_vmem_tokens"] == TEST_ROW_LIMIT
    assert whole["num_vmem_splits"] > 1
    assert "microbatch_rerun" in split["flags"]

    assert advisor.main([*base, *mesh, *verify]) == 0
    assert "microbatch_rerun" not in json.loads(capsys.readouterr().out)["flags"]

    assert advisor.main([*base, *mesh, "--regime-sweep", "--json", *limit]) == 0
    assert json.loads(capsys.readouterr().out)["max_vmem_tokens"] == TEST_ROW_LIMIT

    qwen_bf16 = advisor.resolve_model_profile("qwen3.5-397b", state_dtype="bf16")
    uncapped_wl = advisor.WorkloadSpec(
        phase="verify",
        batch=32,
        spec_tokens=3,
        context=32768,
        tp=8,
        dcp=4,
        ep=8,
        layer_groups=(8, 8, 8, 8, 8, 8, 8, 4),
    )
    capped_wl = dataclasses.replace(uncapped_wl, max_rows_per_call=TEST_ROW_LIMIT)
    uncapped = {
        scope_est.scope: scope_est
        for scope_est in advisor.advise(qwen_bf16, uncapped_wl, "tpu7x").scopes
    }
    capped_rep = advisor.advise(qwen_bf16, capped_wl, "tpu7x")
    capped = {scope_est.scope: scope_est for scope_est in capped_rep.scopes}
    for scope_name in ("layer_group", "whole_step"):
        assert uncapped[scope_name].max_vmem_tokens > TEST_ROW_LIMIT
        assert capped[scope_name].max_vmem_tokens == TEST_ROW_LIMIT
        assert capped[scope_name].num_vmem_splits > uncapped[scope_name].num_vmem_splits
        assert capped[scope_name].step_bound_us > uncapped[scope_name].step_bound_us
    for scope_name in ("per_op", "single_layer"):
        assert (
            capped[scope_name].max_vmem_tokens == uncapped[scope_name].max_vmem_tokens
        )
        assert (
            capped[scope_name].num_vmem_splits == uncapped[scope_name].num_vmem_splits
        )
        assert capped[scope_name].step_bound_us == uncapped[scope_name].step_bound_us


def test_regime_entry_uses_recommended_scope_not_hypothetical() -> None:
    """Verify `RegimeEntry` tracks physics `recommended_scope` and core readiness."""
    k3_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    dec_small = next(
        regime for regime in k3_sweep.regimes if regime.label.startswith("Decode Small")
    )
    assert dec_small.recommended_scope == "whole_step"
    assert dec_small.core_support == "outside_core_limits"
    assert dec_small.core_ready is False
    assert dec_small.core_ready_scope == "per_op"
    assert "kv_or_state_dtype_not_in_core" in dec_small.core_blockers
    whole_sc = next(
        scope_dict
        for scope_dict in dec_small.scopes
        if scope_dict["scope"] == "whole_step"
    )
    assert dec_small.step_bound_us == whole_sc["step_bound_us"]
    assert dec_small.step_upper_us == whole_sc["step_upper_us"]
    assert dec_small.max_vmem_tokens == whole_sc["max_vmem_tokens"]
    serialized = dec_small.to_dict()
    assert serialized["core_support"] == "outside_core_limits"
    assert serialized["core_ready"] is False
    assert serialized["core_ready_scope"] == "per_op"
    assert "kv_or_state_dtype_not_in_core" in cast(
        "tuple[str, ...] | list[str]", serialized["core_blockers"]
    )

    q_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    q_ref = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=constants.RECOMMEND_DEFAULT_BATCH,
            tp=q_sweep.parallelism.tp,
            ep=q_sweep.parallelism.ep,
            dp=q_sweep.parallelism.dp,
            pp=q_sweep.parallelism.pp,
            dcp=q_sweep.parallelism.dcp,
            pcp=q_sweep.parallelism.pcp,
        ),
        "tpu7x",
    )
    q_ref_whole = next(
        scope_est for scope_est in q_ref.scopes if scope_est.scope == "whole_step"
    )
    assert q_sweep.max_vmem_tokens == q_ref_whole.max_vmem_tokens


def test_recommend_parallelism_raises_and_handles_v6e_dcp_and_options() -> None:
    """Verify `recommend_parallelism` rejects OOM/invalid phase and honors EP/DCP."""
    model_profile = advisor.resolve_model_profile("kimi-k3")
    tiny_chip = dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"),
        hbm_capacity_bytes=1024 * 1024,
    )
    with pytest.raises(MegakernelConfigError, match="fits in HBM"):
        advisor.recommend_parallelism(model_profile, tiny_chip)

    with pytest.raises(MegakernelConfigError, match="Unsupported phase"):
        advisor.ParallelismSearchOptions(phase=cast("advisor.Phase", "bogus"))

    v6e_spec = advisor.resolve_chip_spec("v6e")
    qwen35_profile = advisor.resolve_model_profile("qwen3.5-397b")
    par_v6e = advisor.recommend_parallelism(qwen35_profile, v6e_spec)
    assert par_v6e.tp * par_v6e.dp * par_v6e.pp in v6e_spec.topologies
    v6e_sweep = advisor.advise_regimes(qwen35_profile, "v6e")
    assert not v6e_sweep.regimes[0].verdict.startswith("invalid_config(")

    dp2_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=4, dp=2),
    )
    assert len(dp2_sweep.regimes) == EXPECTED_DEFAULT_REGIMES
    for reg in dp2_sweep.regimes:
        assert not reg.verdict.startswith("invalid_config(")
        assert int(str(reg.workload["batch"])) >= int(str(reg.workload["dp"]))

    expected_tp = 8
    expected_ep = 8
    rec_default = advisor.recommend_parallelism(
        qwen35_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(dcp=0),
    )
    assert (rec_default.tp, rec_default.ep, rec_default.dcp) == (
        expected_tp,
        expected_ep,
        1,
    )
    expected_dcp = 4
    rec_explicit = advisor.recommend_parallelism(
        qwen35_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(dcp=expected_dcp, phase="verify"),
    )
    assert (rec_explicit.tp, rec_explicit.ep, rec_explicit.dcp) == (
        expected_tp,
        expected_ep,
        expected_dcp,
    )
    rec_ep_dp = advisor.recommend_parallelism(
        qwen35_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(dp=4, ep=2),
    )
    expected_dp4_tp, expected_dp4_ep = 4, 2
    assert (rec_ep_dp.tp, rec_ep_dp.ep, rec_ep_dp.dp) == (
        expected_dp4_tp,
        expected_dp4_ep,
        4,
    )


def test_cli_and_text_render_layer_group_search(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify `--search-layer-groups` plain-text and JSON outputs."""
    exit_code = advisor.main(
        [
            "--model",
            "kimi-k3",
            "--phase",
            "prefill",
            "--isl",
            "512",
            "--tp",
            "32",
            "--ep",
            "16",
            "--pcp",
            "32",
            "--search-layer-groups",
        ]
    )
    assert exit_code == 0
    stdout_text = capsys.readouterr().out
    assert "Layer-Group Partition Search: kimi-k3" in stdout_text
    assert "one fused kernel per group" in stdout_text

    json_out = tmp_path / "lg_search.json"
    rc_json = advisor.main(
        [
            "--model",
            "kimi-k3",
            "--phase",
            "prefill",
            "--isl",
            "512",
            "--tp",
            "32",
            "--ep",
            "16",
            "--pcp",
            "32",
            "--search-layer-groups",
            "--json",
            str(json_out),
        ]
    )
    assert rc_json == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["best"]["num_groups"] == 1


def test_cli_decoding_sequences_littles_law_and_host_head_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Little's Law decoding sequences, host-head flags, and `--unresolved`."""
    # Closed-form Little's Law: 605.0 * 13.42 / 1000.0 = 8.1191 -> 8 sequences.
    expected_exact_seqs = 8.1191
    expected_rounded_seqs = 8
    exact_seqs, rounded_seqs = advisor.derive_decoding_sequences(605.0, 13.42)
    assert exact_seqs == pytest.approx(expected_exact_seqs, abs=1e-6)
    assert rounded_seqs == expected_rounded_seqs

    rc_littles = advisor.main(
        [
            "estimate",
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--phase",
            "decode",
            "--output-tok-s",
            "605.0",
            "--mean-tpot-ms",
            "13.42",
            "--tp",
            "8",
            "--ep",
            "8",
            "--dcp",
            "4",
            "--json",
        ]
    )
    assert rc_littles == 0
    littles_payload = json.loads(capsys.readouterr().out)
    assert littles_payload["active_tokens"] == expected_rounded_seqs

    cal_args = [
        "estimate",
        "--model",
        "qwen3.5-397b",
        "--state-dtype",
        "bf16",
        "--chip",
        "tpu7x",
        "--phase",
        "decode",
        "--decoding-seqs",
        "8",
        "--tp",
        "8",
        "--ep",
        "8",
        "--dcp",
        "4",
        "--host-head-us",
        "per_op=1800,fused=350",
        "--per-op-step-us",
        "9500",
        "--step-coverage",
        "0.85",
    ]
    assert advisor.main([*cal_args, "--json"]) == 0
    cal_payload = json.loads(capsys.readouterr().out)
    assert cal_payload["gain_basis"] == constants.GAIN_BASIS_CALIBRATED_E2E
    scopes_by_name = {
        scope_dict["scope"]: scope_dict for scope_dict in cal_payload["scopes"]
    }
    expected_per_op_head = 1800.0
    expected_fused_head = 350.0
    assert scopes_by_name["per_op"]["host_head_us"] == expected_per_op_head
    assert scopes_by_name["whole_step"]["host_head_us"] == expected_fused_head

    assert advisor.main(cal_args) == 0
    assert "Whole-server E2E gain (calibrated):" in capsys.readouterr().out

    rc_unresolved = advisor.main(
        [
            "estimate",
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--phase",
            "decode",
            "--tp",
            "8",
            "--ep",
            "8",
            "--dcp",
            "4",
            "--unresolved",
        ]
    )
    assert rc_unresolved == 0
    unres_out = capsys.readouterr().out
    assert "Unresolved Assumptions:" in unres_out
    assert "assumed=" in unres_out
    assert "| affects=" in unres_out
    assert "| settle:" in unres_out
    assert "decoding_sequences:" in unres_out


def test_cli_list_models_physics_only_and_reference_topologies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--list-models` lists all shipped models and pure 6-axis layouts."""
    exit_code = advisor.main(["--list-models"])
    assert exit_code == 0
    listing_text = capsys.readouterr().out
    assert "tpu7x" in listing_text
    assert "v6e" in listing_text
    assert "chip_without_core_budget" in listing_text
    assert "priced from hardware rates only" in listing_text
    assert "tier=" not in listing_text
    assert "declared megakernel" not in listing_text
    assert "not modeled:" not in listing_text

    assert len(advisor.MODEL_PRESETS) > 0
    for slug in advisor.MODEL_PRESETS:
        assert slug in listing_text
        assert advisor.models.MODEL_PRESET_DTYPE_BASIS[slug] == "config"
        deployment = advisor.DEPLOYMENT_PRESETS[slug]
        assert deployment.decode.label() in listing_text
        assert deployment.decode.submodule_label() in listing_text


def test_format_report_core_readiness_and_low_gain_phrasing() -> None:
    """Verify report formatting surfaces core-readiness, blockers, and plain terms."""
    kimi_table = advisor.format_regime_table(advisor.advise_regimes("kimi-k3", "tpu7x"))
    assert "Intensity (FLOP/B)" in kimi_table
    assert "Core Support" in kimi_table
    assert "Core-Ready" in kimi_table
    assert "Core Blockers" in kimi_table
    assert "outside_core_limits" in kimi_table
    assert "core_ready=per_op" in kimi_table
    assert "kv_or_state_dtype_not_in_core" in kimi_table
    assert "% vs per_op)" in kimi_table
    assert "Fusion gain (estimate)=" in kimi_table

    glm_table = advisor.format_regime_table(advisor.advise_regimes("glm-5.2", "tpu7x"))
    assert "[LOW PHYSICS GAIN <1%]" in glm_table
    assert "family_not_in_core" in glm_table


def test_saturation_batch_shared_between_summary_and_regime_rows() -> None:
    """Verify decode and verify saturation rows share unified `saturation_batch`."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    decode_sat = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    verify_sat = next(
        entry
        for entry in sweep.regimes
        if entry.label.startswith("Spec Verify Saturated")
    )
    sat_batch = int(str(decode_sat.workload["batch"]))
    assert f"B={sat_batch}" in decode_sat.label
    verify_rows = int(str(verify_sat.workload["batch"])) * (
        1 + int(str(verify_sat.workload["spec_tokens"]))
    )
    assert verify_rows >= sat_batch

    sat_dp2_layout = models.ParallelLayout(tp=8, ep=8, dp=2, spec_tokens=3)
    expected_unified_batch = 512
    for decode_dp, raw_batch in ((3, 258), (5, 260)):
        decode_layout = models.ParallelLayout(tp=8, ep=8, dp=decode_dp, spec_tokens=3)
        preset = models.DeploymentPreset(
            decode=decode_layout,
            prefill=sat_dp2_layout,
            saturation=sat_dp2_layout,
        )
        base_wl = advisor.WorkloadSpec(
            phase="decode", batch=raw_batch, tp=8, ep=8, dp=decode_dp
        )
        moved = _with_preset_prefill_tagged(
            (
                (f"Decode Saturated (B={raw_batch}, T=1, 32K)", base_wl),
                ("Spec Verify High (B=32, K=3)", base_wl),
            ),
            preset,
        )
        moved_dec_label, moved_dec_wl, _ = next(
            entry for entry in moved if entry[0].startswith("Decode Saturated")
        )
        moved_ver_label, moved_ver_wl, _ = next(
            entry for entry in moved if entry[0].startswith("Spec Verify Saturated")
        )
        assert moved_dec_wl.batch == expected_unified_batch
        assert moved_ver_wl.batch == expected_unified_batch
        assert f"B={expected_unified_batch}" in moved_dec_label
        assert f"B={expected_unified_batch}" in moved_ver_label


def test_cli_accepts_model_dir_and_hbm_utilization_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `--config` resolves local directories and honors HBM cap in reports."""
    model_dir = tmp_path / "qwen_local_dir"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(load_hf_snapshot_config("qwen3.5-397b")), encoding="utf-8"
    )
    cap_fraction = 0.85
    exit_code = advisor.main(
        [
            "--config",
            str(model_dir),
            "--chip",
            "tpu7x",
            "--tp",
            "8",
            "--ep",
            "8",
            "--hbm-utilization-cap",
            str(cap_fraction),
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hbm_utilization_cap"] == pytest.approx(cap_fraction)


def test_advise_regimes_explicit_ep_without_tp_picks_hbm_fitting_tp() -> None:
    """Verify explicit EP without TP evaluates HBM fit using requested EP."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(dp=4, ep=2),
    )
    expected_tp, expected_ep, expected_dcp = 4, 2, 2
    assert sweep.parallelism.tp == expected_tp
    assert sweep.parallelism.ep == expected_ep
    assert sweep.parallelism.dcp == expected_dcp
    direct = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=constants.RECOMMEND_DEFAULT_BATCH,
            tp=expected_tp,
            dp=4,
            ep=expected_ep,
            dcp=expected_dcp,
            pcp=sweep.parallelism.pcp,
        ),
        "tpu7x",
    )
    assert sweep.parallelism.hbm_used_gb == pytest.approx(direct.hbm_used_gb)
    assert all(
        entry.hbm_fits
        for entry in sweep.regimes
        if not entry.label.startswith("Decode Saturated")
    )

    sweep_dcp1 = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(dp=4, ep=2, dcp=1),
    )
    expected_dcp1_tp = 8
    assert sweep_dcp1.parallelism.tp == expected_dcp1_tp
    assert sweep_dcp1.parallelism.ep == expected_ep
    assert sweep_dcp1.parallelism.dcp == 1
    direct_dcp1 = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=constants.RECOMMEND_DEFAULT_BATCH,
            tp=expected_dcp1_tp,
            dp=4,
            ep=expected_ep,
            dcp=1,
            pcp=sweep_dcp1.parallelism.pcp,
        ),
        "tpu7x",
    )
    assert sweep_dcp1.parallelism.hbm_used_gb == pytest.approx(direct_dcp1.hbm_used_gb)
    assert all(entry.hbm_fits for entry in sweep_dcp1.regimes)


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_cli_sweep_json_matches_advise_regimes_exact(
    model_slug: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI `--regime-sweep --json` matches `advise_regimes` JSON verbatim."""
    exit_code = advisor.main(["--model", model_slug, "--regime-sweep", "--json"])
    assert exit_code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    api_payload = json.loads(json.dumps(sweep.to_dict()))
    assert cli_payload == api_payload
    assert all(
        item["name"] != "decoding_sequences"
        for item in sweep.regimes[0].unresolved_assumptions
    )


def test_regime_table_vmem_header_names_single_layer_when_whole_step_infeasible() -> (
    None
):
    """Verify sweep VMEM header labels `single_layer` when `whole_step` overflows."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_budget_mib=6.5)
        ),
    )
    table = advisor.format_regime_table(sweep)
    assert "(single_layer, 2-slot DMA)" in table
    assert "Ideal-kernel VMEM ceiling (whole_step," not in table


def test_text_format_constants_decode_ref_and_none_ring_safety() -> None:
    """Verify gain constant, None ring safety, empty bands, and Decode Med ref."""
    assert text_format.GAIN_BASIS_CALIBRATED_E2E is constants.GAIN_BASIS_CALIBRATED_E2E
    base_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    empty_band_metrics = dict(base_report.metrics)
    empty_band_metrics["launch_gap_us"] = {
        **base_report.metrics["launch_gap_us"],
        "band": [],
    }
    patched_report = dataclasses.replace(base_report, metrics=empty_band_metrics)
    rendered = text_format.format_advisor_summary(patched_report, explain=True)
    assert "Provenance Breakdown:" in rendered

    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    first_entry = sweep.regimes[0]
    none_ring_scopes = tuple(
        {**scope_dict, "selected_dense_slots": None, "selected_expert_slots": None}
        for scope_dict in first_entry.scopes
    )
    patched_sweep = dataclasses.replace(
        sweep,
        regimes=(dataclasses.replace(first_entry, scopes=none_ring_scopes),),
    )
    assert "ring=-" in text_format.format_regime_table(patched_sweep)

    decode_med = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Med")
    )
    med_step_item = next(
        item
        for item in decode_med.unresolved_assumptions
        if item["name"] == "per_op_step_us"
    )
    table = text_format.format_regime_table(sweep, unresolved=True)
    unres_section = table.split("Unresolved Assumptions (Decode Reference):", 1)[1]
    assert f"per_op_step_us: assumed={med_step_item['value']}" in unres_section


def test_tailoring_guide_derives_row_tile_and_handles_dense_models() -> None:
    """Verify tailoring guide derives row tile, dense rules, and core-limit note."""
    v6e_sweep = advisor.advise_regimes("kimi-k3", "v6e")
    assert "T < 8" in v6e_sweep.tailoring_guide[0]
    assert "T >= 8" in v6e_sweep.tailoring_guide[0]
    assert "T < 32" not in v6e_sweep.tailoring_guide[0]
    assert "outside_core_limits" in v6e_sweep.tailoring_guide[0]

    glm_sweep = advisor.advise_regimes("glm-5.2", "tpu7x")
    assert "outside_core_limits" in glm_sweep.tailoring_guide[0]

    dense_profile = models.finalize_model_profile(
        advisor.ModelProfile(
            name="dense-small-gqa",
            num_layers=8,
            hidden_size=4096,
            intermediate_size=14336,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            weight_dtype="fp8",
            kv_dtype="fp8",
        )
    )
    dense_sweep = advisor.advise_regimes(
        dense_profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8),
    )
    joined_guide = "\n".join(dense_sweep.tailoring_guide)
    assert "dense_mlp" in joined_guide
    assert "masked_on_chip" not in joined_guide
    assert (
        f"({dense_sweep.max_vmem_tokens} < T <= {dense_sweep.ridge_tokens}"
        not in joined_guide
    )


@pytest.mark.parametrize(
    ("argv", "expected_match"),
    [
        pytest.param(
            ["--config", ""], r"--config path must not be empty", id="config-empty"
        ),
        pytest.param(
            ["--config", "   "],
            r"--config path must not be empty",
            id="config-whitespace",
        ),
        pytest.param(
            ["--hf-repo", "   "],
            r"--hf-repo must not be empty",
            id="hf-repo-whitespace",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--json", ""],
            r"--json path must not be empty",
            id="json-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--json", "   "],
            r"--json path must not be empty",
            id="json-whitespace",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--json", "{out_dir}"],
            r"--json path is a directory",
            id="json-dir",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--measurements", ""],
            r"--measurements must not be empty",
            id="measurements-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--measurements", "   "],
            r"--measurements must not be empty",
            id="measurements-whitespace",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--measurements", "{out_dir}"],
            r"--measurements path is a directory",
            id="measurements-dir",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", ""],
            r"--chip must not be empty",
            id="chip-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", "   "],
            r"--chip must not be empty",
            id="chip-whitespace",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--act-dtype", ""],
            r"--act-dtype must not be empty",
            id="act-dtype-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--kv-dtype", ""],
            r"--kv-dtype must not be empty",
            id="kv-dtype-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--state-dtype", ""],
            r"--state-dtype must not be empty",
            id="state-dtype-empty",
        ),
    ],
)
def test_cli_rejects_empty_and_directory_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_match: str,
) -> None:
    """Reject empty, whitespace, and directory values on CLI path and name flags."""
    monkeypatch.chdir(tmp_path)
    qwen_snapshot = load_hf_snapshot("qwen3.5-397b")
    (tmp_path / "config.json").write_text(
        json.dumps(qwen_snapshot["config"]), encoding="utf-8"
    )
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    before = set(tmp_path.iterdir())
    resolved_argv = [token.format(out_dir=out_dir) for token in argv]
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(resolved_argv)
    assert set(tmp_path.iterdir()) == before, f"{resolved_argv} modified cwd files"


def test_cli_json_matches_api_over_case_grid(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI JSON output matches `advise()` verbatim across base case grid."""
    for label, slug, profile, phase, lay_name, case_workload in iter_case_grid():
        if (
            lay_name not in ("preset", "tp_ep_only")
            or label != f"{slug}/{phase}/{lay_name}"
        ):
            continue
        argv = [
            "--model",
            slug,
            "--phase",
            phase,
            "--batch",
            str(case_workload.batch),
            "--isl",
            str(case_workload.isl),
            "--osl",
            str(case_workload.osl),
            "--context",
            str(case_workload.context),
            "--tp",
            str(case_workload.tp),
            "--ep",
            str(case_workload.ep),
            "--dp",
            str(case_workload.dp),
            "--pp",
            str(case_workload.pp),
            "--dcp",
            str(case_workload.dcp),
            "--pcp",
            str(case_workload.pcp),
            "--json",
        ]
        if case_workload.spec_tokens > 0:
            argv.extend(["--spec-tokens", str(case_workload.spec_tokens)])
        if case_workload.chunk_size > 0:
            argv.extend(["--chunk-size", str(case_workload.chunk_size)])
        exit_code = advisor.main(argv)
        cli_payload = json.loads(capsys.readouterr().out)
        api_rep = advisor.advise(
            profile, dataclasses.replace(case_workload, batch_explicit=True), "tpu7x"
        )
        api_payload = json.loads(json.dumps(api_rep.to_dict()))
        assert cli_payload == api_payload, f"{label}: CLI JSON != advise()"
        expected_exit_code = (
            constants.INVALID_CONFIG_EXIT_CODE
            if api_rep.verdict.startswith("invalid_config(")
            else 0
        )
        assert exit_code == expected_exit_code, (
            f"{label}: exit_code={exit_code} != {expected_exit_code}"
        )


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_auto_layout_fits_hbm_when_a_searched_layout_fits(model_slug: str) -> None:
    """Verify auto-search finds HBM-fitting DCP layout for each preset."""
    sweep = advisor.advise_regimes(
        model_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    decode_high = [
        entry for entry in sweep.regimes if entry.label.startswith("Decode High")
    ]
    assert decode_high
    assert all(entry.hbm_fits is True for entry in decode_high)


def test_auto_layout_honors_explicit_dcp() -> None:
    """Verify explicit `dcp=1` in `RegimeSweepOptions` overrides DCP search."""
    sweep_explicit = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(dcp=1),
    )
    assert sweep_explicit.parallelism.dcp == 1


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_sweep_rows_validate_for_every_preset_role(model_slug: str) -> None:
    """Verify sweep prefill OSL=0 across every shipped model preset."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    for entry in sweep.regimes:
        if entry.phase == "prefill":
            assert entry.workload["osl"] == constants.DEFAULT_PREFILL_OSL


def test_sweep_roles_validate_custom_layer_groups() -> None:
    """Verify zero-spec saturation fallback and role-scoped `layer_groups`."""
    profile = advisor.resolve_model_profile("kimi-k3")
    chip_tpu7x = resolve_chip_spec("tpu7x")
    base_preset = advisor.DEPLOYMENT_PRESETS["kimi-k3"]
    assert base_preset.saturation is not None
    half_layers = profile.num_layers // 2
    decode_groups = (half_layers, profile.num_layers - half_layers)
    custom_preset = models.DeploymentPreset(
        decode=dataclasses.replace(
            base_preset.decode, spec_tokens=0, layer_groups=decode_groups
        ),
        prefill=dataclasses.replace(base_preset.prefill, layer_groups=()),
        saturation=dataclasses.replace(base_preset.saturation, layer_groups=()),
        prefill_windows=base_preset.prefill_windows,
    )
    base_wl = advisor.WorkloadSpec(
        tp=custom_preset.decode.tp,
        ep=custom_preset.decode.ep,
        dp=custom_preset.decode.dp,
        pp=custom_preset.decode.pp,
        dcp=custom_preset.decode.dcp,
        pcp=custom_preset.decode.pcp,
        layer_groups=decode_groups,
        batch_explicit=True,
    )
    moved = _with_preset_prefill_tagged(
        _build_reference_workloads(base_wl, constants.DEFAULT_SPEC_TOKENS),
        custom_preset,
    )
    for label, role_wl, _ in moved:
        advisor.validate_advise_inputs(profile, role_wl, chip_tpu7x)
        if role_wl.phase == "prefill" or "Saturated" in label:
            assert role_wl.layer_groups == ()


def test_cli_kv_dtype_override_and_core_readiness_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--kv-dtype` overrides, fail-closed invalid dtypes, and core output."""
    base_cmd = [
        "--model",
        "qwen3.5-397b",
        "--chip",
        "tpu7x",
        "--tp",
        "8",
        "--ep",
        "8",
        "--batch",
        "8",
    ]
    assert advisor.main([*base_cmd, "--kv-dtype", "fp8_e4m3fn", "--json"]) == 0
    fp8_payload = json.loads(capsys.readouterr().out)
    assert fp8_payload["recommended_scope"] == "whole_step"
    assert fp8_payload["core_support"] == "within_core_limits"
    assert fp8_payload["core_ready"] is True
    assert fp8_payload["core_blockers"] == []
    assert fp8_payload["core_ready_scope"] == "whole_step"

    assert advisor.main([*base_cmd, "--kv-dtype", "bf16", "--json"]) == 0
    bf16_payload = json.loads(capsys.readouterr().out)
    assert bf16_payload["recommended_scope"] == "whole_step"
    assert bf16_payload["core_support"] == "outside_core_limits"
    assert bf16_payload["core_ready"] is False
    assert bf16_payload["core_ready_scope"] == "per_op"
    assert "kv_or_state_dtype_not_in_core" in bf16_payload["core_blockers"]

    assert advisor.main([*base_cmd, "--kv-dtype", "bf16"]) == 0
    text_out = capsys.readouterr().out
    assert "Recommended: whole_step" in text_out
    assert (
        "Core Readiness: outside_core_limits "
        "(core_ready=False, core_ready_scope=per_op, "
        "core_blockers=kv_or_state_dtype_not_in_core)"
    ) in text_out
    assert "Blocked by: kv_or_state_dtype_not_in_core" in text_out

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--regime-sweep",
                "--kv-dtype",
                "bf16",
                "--json",
            ]
        )
        == 0
    )
    sweep_json = json.loads(capsys.readouterr().out)
    assert "kv=bf16" in sweep_json["model_sources"]["dtypes"]
    decode_small = next(
        reg for reg in sweep_json["regimes"] if reg["label"].startswith("Decode Small")
    )
    assert decode_small["recommended_scope"] == "whole_step"
    assert decode_small["core_support"] == "outside_core_limits"
    assert decode_small["core_ready"] is False
    assert decode_small["core_ready_scope"] == "per_op"
    assert "kv_or_state_dtype_not_in_core" in decode_small["core_blockers"]


@pytest.mark.parametrize(
    ("bad_kv_dtype", "expected_match"),
    [
        pytest.param(
            "invalid_dtype",
            r"Unsupported kv_dtype='invalid_dtype'",
            id="unsupported-kv-dtype",
        ),
        pytest.param(
            "   ",
            r"--kv-dtype must not be empty",
            id="whitespace-kv-dtype",
        ),
    ],
)
def test_cli_rejects_invalid_kv_dtypes(bad_kv_dtype: str, expected_match: str) -> None:
    """Verify `--kv-dtype` fails closed on unknown or whitespace dtype values."""
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--chip",
                "tpu7x",
                "--tp",
                "8",
                "--ep",
                "8",
                "--batch",
                "8",
                "--kv-dtype",
                bad_kv_dtype,
            ]
        )


def test_format_regime_table_empty_sweep_and_compact_blocker_rows() -> None:
    """Verify empty sweeps format cleanly and long blocker lists compact in rows."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    empty_table = advisor.format_regime_table(dataclasses.replace(sweep, regimes=()))
    assert "Request Regime" in empty_table
    assert "Core Blockers" in empty_table
    assert "Investment Triage" not in empty_table

    long_blockers = ("blocker_a", "blocker_b", "blocker_c", "blocker_d")
    patched_entry = dataclasses.replace(
        sweep.regimes[0],
        core_support="outside_core_limits",
        core_blockers=long_blockers,
    )
    compact_table = advisor.format_regime_table(
        dataclasses.replace(sweep, regimes=(patched_entry,))
    )
    table_part, triage_part = compact_table.split("Investment Triage", 1)
    assert "blocker_a, blocker_b (+2)" in table_part
    assert "blocker_c" not in table_part
    assert "Core Blockers: blocker_a, blocker_b, blocker_c, blocker_d" in triage_part


def _opt_workload_float(workload_map: Mapping[str, object], key: str) -> float | None:
    """Return optional finite float from `workload_map[key]` or `None`."""
    raw = workload_map.get(key)
    return None if raw is None else specs.scalar_float(raw, key)


def _rebuild_sweep_workload(
    workload_map: Mapping[str, object],
) -> advisor.WorkloadSpec:
    """Rebuild an unpinned `WorkloadSpec` from a serialized `RegimeEntry.workload`."""
    eff_raw = specs.as_mapping(workload_map.get("efficiency"))
    efficiency = (
        advisor.EfficiencySpec(
            eta_hbm=specs.scalar_float(eff_raw["eta_hbm"], "eta_hbm"),
            eta_dense=specs.scalar_float(eff_raw["eta_dense"], "eta_dense"),
            eta_moe_grouped=specs.scalar_float(
                eff_raw["eta_moe_grouped"], "eta_moe_grouped"
            ),
            eta_ici=specs.scalar_float(eff_raw["eta_ici"], "eta_ici"),
        )
        if eff_raw is not None
        else advisor.EfficiencySpec()
    )
    ring_raw = specs.as_mapping(workload_map.get("ring_plan"))
    ring_plan = (
        advisor.RingPlan(
            dense_slots=specs.scalar_int(ring_raw["dense_slots"], "dense_slots"),
            expert_slots=specs.scalar_int(ring_raw["expert_slots"], "expert_slots"),
            dense_slot_bytes=specs.scalar_int(
                ring_raw["dense_slot_bytes"], "dense_slot_bytes"
            ),
            expert_slot_bytes=specs.scalar_int(
                ring_raw["expert_slot_bytes"], "expert_slot_bytes"
            ),
            compiler_spill_reserve_bytes=specs.scalar_int(
                ring_raw["compiler_spill_reserve_bytes"],
                "compiler_spill_reserve_bytes",
            ),
        )
        if ring_raw is not None
        else None
    )
    return advisor.WorkloadSpec(
        phase=cast("advisor.Phase", str(workload_map["phase"])),
        batch=specs.scalar_int(workload_map["batch"], "batch"),
        isl=specs.scalar_int(workload_map["isl"], "isl"),
        osl=specs.scalar_int(workload_map["osl"], "osl"),
        context=specs.scalar_int(workload_map["context"], "context"),
        prefix_hit_rate=specs.scalar_float(
            workload_map["prefix_hit_rate"], "prefix_hit_rate"
        ),
        spec_tokens=specs.scalar_int(workload_map["spec_tokens"], "spec_tokens"),
        chunk_size=specs.scalar_int(workload_map["chunk_size"], "chunk_size"),
        microbatches=specs.scalar_int(workload_map["microbatches"], "microbatches"),
        tp=specs.scalar_int(workload_map["tp"], "tp"),
        pp=specs.scalar_int(workload_map["pp"], "pp"),
        dp=specs.scalar_int(workload_map["dp"], "dp"),
        ep=specs.scalar_int(workload_map["ep"], "ep"),
        kv_split=specs.scalar_int(workload_map["kv_split"], "kv_split"),
        dcp=specs.scalar_int(workload_map["dcp"], "dcp"),
        pcp=specs.scalar_int(workload_map["pcp"], "pcp"),
        segment_layers=specs.scalar_int(
            workload_map["segment_layers"], "segment_layers"
        ),
        layer_groups=specs.int_tuple(workload_map.get("layer_groups"), "layer_groups"),
        moe_mode=cast("advisor.MoEMode", str(workload_map["moe_mode"])),
        vmem_alias=specs.scalar_bool(workload_map["vmem_alias"], "vmem_alias"),
        vmem_fit_headroom=specs.scalar_bool(
            workload_map["vmem_fit_headroom"], "vmem_fit_headroom"
        ),
        op_overhead_us=_opt_workload_float(workload_map, "op_overhead_us"),
        vmem_budget_mib=_opt_workload_float(workload_map, "vmem_budget_mib"),
        dma_buffers=specs.scalar_int(workload_map["dma_buffers"], "dma_buffers"),
        ring_plan=ring_plan,
        objective=cast("advisor.ObjectiveMode", str(workload_map["objective"])),
        hbm_utilization_cap=specs.scalar_float(
            workload_map["hbm_utilization_cap"], "hbm_utilization_cap"
        ),
        dispatch_regime=cast(
            "advisor.DispatchRegime", str(workload_map["dispatch_regime"])
        ),
        efficiency=efficiency,
        max_rows_per_call=specs.scalar_int(
            workload_map["max_rows_per_call"], "max_rows_per_call"
        ),
        host_head_per_op_us=specs.scalar_float(
            workload_map["host_head_per_op_us"], "host_head_per_op_us"
        ),
        host_head_fused_us=specs.scalar_float(
            workload_map["host_head_fused_us"], "host_head_fused_us"
        ),
        host_head_explicit=specs.scalar_bool(
            workload_map["host_head_explicit"], "host_head_explicit"
        ),
        per_op_step_us=_opt_workload_float(workload_map, "per_op_step_us"),
        step_coverage=_opt_workload_float(workload_map, "step_coverage"),
        batch_explicit=specs.scalar_bool(
            workload_map["batch_explicit"], "batch_explicit"
        ),
        latent_proj_tp=specs.scalar_int(
            workload_map.get("latent_proj_tp", 0), "latent_proj_tp"
        ),
    )


def _check_regime_entry_against_per_op(
    entry: advisor.RegimeEntry,
    tag: str,
    violations: list[str],
) -> None:
    """Append floor and estimate violations comparing RegimeEntry against per_op."""
    if entry.recommended_scope == "per_op":
        return
    rec_scope = next(
        scope_dict
        for scope_dict in entry.scopes
        if scope_dict.get("scope") == entry.recommended_scope
    )
    per_op_scope = next(
        scope_dict for scope_dict in entry.scopes if scope_dict.get("scope") == "per_op"
    )
    rec_est = specs.scalar_float(rec_scope["step_achievable_us"], "step_achievable_us")
    per_op_est = specs.scalar_float(
        per_op_scope["step_achievable_us"], "step_achievable_us"
    )
    if rec_est > per_op_est:
        violations.append(
            f"{tag} | entry_fused_est_le_per_op | "
            f"rec={entry.recommended_scope} est={rec_est}>{per_op_est}"
        )
    rec_floor = specs.scalar_float(rec_scope["step_bound_us"], "step_bound_us")
    per_op_floor = specs.scalar_float(per_op_scope["step_bound_us"], "step_bound_us")
    if rec_floor > per_op_floor:
        violations.append(
            f"{tag} | entry_fused_floor_le_per_op | "
            f"rec={entry.recommended_scope} floor={rec_floor}>{per_op_floor}"
        )


@pytest.mark.parametrize("preset_slug", PRESET_SLUGS)
@pytest.mark.parametrize("moe_setting", MOE_SETTINGS)
def test_sweep_regime_grid_cross_field_invariants(
    preset_slug: str,
    moe_setting: str,
) -> None:
    """Verify 12 per-report and sweep-entry invariants across preset regimes."""
    profile = advisor.resolve_model_profile(preset_slug)
    sweep = advisor.advise_regimes(profile, "tpu7x")
    assert sweep.regimes
    violations: list[str] = []
    for entry in sweep.regimes:
        tag = f"{preset_slug} | {entry.label}"
        if moe_setting == "unpinned":
            _check_regime_entry_against_per_op(entry, tag, violations)
        rebuilt = specs.workload_spec_from_mapping(entry.workload)
        if moe_setting == "unpinned":
            # Reset serialized pinning so unpinned sweep re-evaluates MoE mode search.
            rebuilt = dataclasses.replace(rebuilt, moe_mode_explicit=False)
        workload = _apply_moe_setting(rebuilt, moe_setting)
        if moe_setting == "unpinned":
            assert not workload.moe_mode_explicit
        report = advisor.advise(profile, workload, "tpu7x")
        _check_scope_envelope_invariants(report, tag, violations)
        _check_verdict_and_core_invariants(report, tag, violations)
    assert not violations, (
        f"{preset_slug} ({moe_setting}) {len(violations)} violations: "
        f"{'; '.join(violations[:MAX_SHOWN_VIOLATIONS])}"
    )


def test_cli_moe_mode_pins_when_passed_and_searches_when_omitted(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--moe-mode` pins selection while omission searches admissible modes."""
    base_argv = [
        "--model",
        "qwen3.5-397b",
        "--batch",
        "600",
        "--context",
        "32768",
        "--tp",
        "2",
        "--dp",
        "4",
        "--ep",
        "8",
    ]
    assert advisor.main([*base_argv, "--moe-mode", "masked_on_chip"]) == 0
    pinned_out = capsys.readouterr().out
    assert "Recommended: per_op [moe=grouped_in_hbm]" in pinned_out
    assert "build=False" in pinned_out

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--batch",
                "16",
                "--context",
                "4096",
                "--tp",
                "8",
                "--ep",
                "8",
                "--moe-mode",
                "masked_on_chip",
            ]
        )
        == 0
    )
    low_batch_pinned = capsys.readouterr().out
    assert "Recommended: whole_step [moe=masked_on_chip]" in low_batch_pinned
    assert "build=True" in low_batch_pinned

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--batch",
                "600",
                "--context",
                "32768",
                "--tp",
                "2",
                "--dp",
                "8",
                "--ep",
                "16",
                "--moe-mode",
                "grouped_on_chip",
            ]
        )
        == 0
    )
    ici_multi_host_out = capsys.readouterr().out
    assert "Recommended: whole_step [moe=grouped_on_chip]" in ici_multi_host_out
    assert "build=True" in ici_multi_host_out

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--batch",
                "9600",
                "--context",
                "32768",
                "--tp",
                "2",
                "--dp",
                "128",
                "--ep",
                "256",
                "--moe-mode",
                "grouped_on_chip",
            ]
        )
        == 0
    )
    cross_slice_out = capsys.readouterr().out
    assert "Recommended: single_layer [moe=grouped_on_chip]" in cross_slice_out
    assert "build=False" in cross_slice_out

    assert advisor.main(base_argv) == 0
    unpinned_out = capsys.readouterr().out
    assert "Recommended: whole_step [moe=grouped_on_chip]" in unpinned_out
    assert "build=True" in unpinned_out


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--dp", "2"],
        ["--chip", "v6e"],
        ["--objective", "both"],
        ["--no-vmem-alias"],
        ["--json"],
        ["--unresolved"],
        ["--kv-dtype", "fp8"],
    ],
    ids=[
        "dp",
        "chip",
        "objective",
        "no-vmem-alias",
        "json",
        "unresolved",
        "kv-dtype",
    ],
)
def test_list_models_rejects_every_other_argument(extra_args: list[str]) -> None:
    """Verify `--list-models` rejects every extra CLI argument."""
    with pytest.raises(MegakernelConfigError, match="--list-models cannot be combined"):
        advisor.main(["--list-models", *extra_args])


def test_no_deployment_preset_requires_sweep_mode() -> None:
    """Verify `--no-deployment-preset` fails outside sweep mode and succeeds inside."""
    with pytest.raises(MegakernelConfigError, match="--no-deployment-preset"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--ep",
                "8",
                "--no-deployment-preset",
            ]
        )
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--regime-sweep",
            "--no-deployment-preset",
        ]
    )
    assert exit_code == 0


def test_search_layer_groups_rejects_non_step_objective() -> None:
    """Verify `--search-layer-groups` rejects non-step objectives and runs `step`."""
    for bad_objective in ("throughput", "both"):
        with pytest.raises(MegakernelConfigError, match="--objective"):
            advisor.main(
                [
                    "--model",
                    "qwen3.5-397b",
                    "--tp",
                    "8",
                    "--ep",
                    "8",
                    "--search-layer-groups",
                    "--objective",
                    bad_objective,
                ]
            )
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--search-layer-groups",
            "--objective",
            "step",
        ]
    )
    assert exit_code == 0


def test_main_help_lists_estimate_subcommand() -> None:
    """Verify main parser help output documents the `estimate` subcommand."""
    help_text = advisor.build_parser().format_help()
    assert "estimate" in help_text


def test_regime_table_tags_rows_over_hbm_pool_cap() -> None:
    """Verify regime table tags pool-cap overflow rows without altering physical OOM."""
    # 46.35 GB cap < non-saturated (49.7-55.2 GB) < 103 GB < saturated (104.9 GB).
    cap_fraction = 0.45
    model_profile = advisor.resolve_model_profile("qwen3.5-397b", state_dtype="fp32")
    sweep_report = advisor.advise_regimes(
        model_profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(hbm_utilization_cap=cap_fraction)
        ),
    )
    overflow_rows = [
        regime_entry
        for regime_entry in sweep_report.regimes
        if regime_entry.hbm_fits and regime_entry.hbm_pool_overflow
    ]
    oom_rows = [
        regime_entry
        for regime_entry in sweep_report.regimes
        if not regime_entry.hbm_fits
    ]
    assert overflow_rows
    assert oom_rows
    table_text = advisor.format_regime_table(sweep_report)
    assert table_text.count(" [HBM POOL OVERFLOW]") == len(overflow_rows)
    assert table_text.count("[PHYSICAL OOM]") == len(oom_rows)


def test_recommend_parallelism_honors_requested_tp() -> None:
    """Verify `recommend_parallelism` restricts search to an explicit `tp` value."""
    requested_tp = 16
    model_profile = advisor.resolve_model_profile("qwen3.5-397b")
    recommendation = advisor.recommend_parallelism(
        model_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(tp=requested_tp),
    )
    assert recommendation.tp == requested_tp


def test_requested_tp_wider_than_linear_key_heads_matches_explicit_layout() -> None:
    """Verify requested TP wider than linear key heads matches explicit layout rules."""
    requested_tp = 32
    model_profile = advisor.resolve_model_profile("qwen3.5-397b")
    assert requested_tp > model_profile.linear_key_heads
    assert requested_tp % model_profile.linear_key_heads == 0
    recommendation = advisor.recommend_parallelism(
        model_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(tp=requested_tp),
    )
    assert recommendation.tp == requested_tp
    explicit_report = advisor.advise(
        model_profile,
        advisor.WorkloadSpec(
            phase="decode",
            batch=constants.RECOMMEND_DEFAULT_BATCH,
            tp=requested_tp,
            ep=recommendation.ep,
        ),
        "tpu7x",
    )
    assert not explicit_report.verdict.startswith("invalid_config(")


def test_saturation_batch_stays_within_cap_for_wide_dp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify saturation batch is the largest DP multiple within cap for wide DP."""
    wide_dp = 16
    assert constants.SATURATION_BATCH_CAP % wide_dp != 0
    base_preset = advisor.DEPLOYMENT_PRESETS["qwen3.5-397b"]
    assert base_preset.saturation is not None
    custom_preset = models.DeploymentPreset(
        decode=base_preset.decode,
        prefill=base_preset.prefill,
        saturation=dataclasses.replace(base_preset.saturation, dp=wide_dp),
        prefill_windows=base_preset.prefill_windows,
        source=base_preset.source,
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, "qwen3.5-397b": custom_preset}),
    )
    sweep_report = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    saturated_rows = [
        regime_entry
        for regime_entry in sweep_report.regimes
        if regime_entry.label.startswith(("Decode Saturated", "Spec Verify Saturated"))
    ]
    assert saturated_rows
    for regime_entry in saturated_rows:
        saturated_batch = int(str(regime_entry.workload["batch"]))
        assert (
            constants.SATURATION_BATCH_CAP - wide_dp
            < saturated_batch
            <= constants.SATURATION_BATCH_CAP
        )
        assert saturated_batch % wide_dp == 0


def test_saturated_verify_row_uses_saturation_layout_draft_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify saturated verify row uses `saturation.spec_tokens` when configured."""
    decode_draft_tokens = 3
    saturation_draft_tokens = 7
    base_preset = advisor.DEPLOYMENT_PRESETS["qwen3.5-397b"]
    assert base_preset.saturation is not None
    custom_preset = models.DeploymentPreset(
        decode=dataclasses.replace(base_preset.decode, spec_tokens=decode_draft_tokens),
        prefill=base_preset.prefill,
        saturation=dataclasses.replace(
            base_preset.saturation, spec_tokens=saturation_draft_tokens
        ),
        prefill_windows=base_preset.prefill_windows,
        source=base_preset.source,
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, "qwen3.5-397b": custom_preset}),
    )
    sweep_report = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    verify_saturated = next(
        regime_entry
        for regime_entry in sweep_report.regimes
        if regime_entry.label.startswith("Spec Verify Saturated")
    )
    assert verify_saturated.workload["spec_tokens"] == saturation_draft_tokens
    assert f"K={saturation_draft_tokens}" in verify_saturated.label


@dataclasses.dataclass(frozen=True, slots=True)
class _FlagCoverageCase:
    """One CLI flag-coverage test row pairing baseline and modified invocations."""

    case_label: str
    baseline_argv: tuple[str, ...]
    modified_argv: tuple[str, ...]
    field_key: str
    expected_baseline: object = None
    expected_modified: object = None
    expected_delta: float | None = None


FLAG_COVERAGE_MODEL = "qwen3.5-397b"
FLAG_COVERAGE_PROFILE = models.MODEL_PRESETS[FLAG_COVERAGE_MODEL]
FLAG_COVERAGE_TP = 8
FLAG_COVERAGE_PREFILL_BATCH = 8
FLAG_COVERAGE_PREFILL_ISL = 4096
FLAG_COVERAGE_MICROBATCHES = 8
FLAG_COVERAGE_PREFIX_HIT_RATE = 0.5
FLAG_COVERAGE_SEGMENT_LAYERS = 10
FLAG_COVERAGE_LAYER_GROUPS = (30, 30)
FLAG_COVERAGE_OP_OVERHEAD_US = 5.0
FLAG_COVERAGE_KV_SPLIT = 2
FLAG_COVERAGE_PER_OP_CALLS = (
    constants.SUBLAYER_BOUNDARIES_PER_LAYER * FLAG_COVERAGE_PROFILE.num_layers
)
FLAG_COVERAGE_KV_SPLIT_CONTEXT = (
    constants.DEFAULT_PREFILL_ISL + constants.DEFAULT_DECODE_OSL // 2
)
FLAG_COVERAGE_KV_BYTES_PER_ELEMENT = constants.DTYPE_BYTES[
    FLAG_COVERAGE_PROFILE.kv_dtype
]
FLAG_COVERAGE_LOCAL_KV_HEADS_WITHOUT_SPLIT = max(
    1, math.ceil(FLAG_COVERAGE_PROFILE.num_kv_heads / FLAG_COVERAGE_TP)
)
FLAG_COVERAGE_LOCAL_KV_HEADS_WITH_SPLIT = max(
    1,
    math.ceil(
        FLAG_COVERAGE_PROFILE.num_kv_heads
        / max(1, FLAG_COVERAGE_TP // FLAG_COVERAGE_KV_SPLIT)
    ),
)
FLAG_COVERAGE_RESIDENT_KV_BYTES_WITHOUT_SPLIT = (
    FLAG_COVERAGE_PROFILE.num_attention_layers
    * constants.RECOMMEND_DEFAULT_BATCH
    * FLAG_COVERAGE_KV_SPLIT_CONTEXT
    * 2
    * FLAG_COVERAGE_LOCAL_KV_HEADS_WITHOUT_SPLIT
    * FLAG_COVERAGE_PROFILE.head_dim
    * FLAG_COVERAGE_KV_BYTES_PER_ELEMENT
)
FLAG_COVERAGE_RESIDENT_KV_BYTES_WITH_SPLIT = (
    FLAG_COVERAGE_PROFILE.num_attention_layers
    * constants.RECOMMEND_DEFAULT_BATCH
    * FLAG_COVERAGE_KV_SPLIT_CONTEXT
    * 2
    * FLAG_COVERAGE_LOCAL_KV_HEADS_WITH_SPLIT
    * FLAG_COVERAGE_PROFILE.head_dim
    * FLAG_COVERAGE_KV_BYTES_PER_ELEMENT
    / FLAG_COVERAGE_KV_SPLIT
)
# Saved resident KV: 15 layers * 16 batch * 4608 ctx * 2 * 1 head * 256 dim * 1 B
# minus 1/2 split = (566231040 - 283115520) / 1e9 = 0.28311552 GB.
FLAG_COVERAGE_SAVED_RESIDENT_KV_GB = (
    FLAG_COVERAGE_RESIDENT_KV_BYTES_WITHOUT_SPLIT
    - FLAG_COVERAGE_RESIDENT_KV_BYTES_WITH_SPLIT
) / verdict.BYTES_PER_GB
FLAG_COVERAGE_BASE_ARGV = (
    "--model",
    FLAG_COVERAGE_MODEL,
    "--tp",
    str(FLAG_COVERAGE_TP),
    "--ep",
    str(FLAG_COVERAGE_TP),
)
FLAG_COVERAGE_PREFILL_ARGV = (
    *FLAG_COVERAGE_BASE_ARGV,
    "--phase",
    "prefill",
    "--batch",
    str(FLAG_COVERAGE_PREFILL_BATCH),
    "--isl",
    str(FLAG_COVERAGE_PREFILL_ISL),
)
FLAG_COVERAGE_CASES = [
    _FlagCoverageCase(
        case_label="microbatches",
        baseline_argv=FLAG_COVERAGE_PREFILL_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_PREFILL_ARGV,
            "--microbatches",
            str(FLAG_COVERAGE_MICROBATCHES),
        ),
        field_key="active_tokens",
        # 8 batch * 4096 isl = 32768 unsplit active prefill tokens.
        expected_baseline=FLAG_COVERAGE_PREFILL_BATCH * FLAG_COVERAGE_PREFILL_ISL,
        # 8 batch * 4096 isl // 8 microbatches = 4096 tokens per microbatch.
        expected_modified=(
            FLAG_COVERAGE_PREFILL_BATCH
            * FLAG_COVERAGE_PREFILL_ISL
            // FLAG_COVERAGE_MICROBATCHES
        ),
    ),
    _FlagCoverageCase(
        case_label="prefix-hit-rate",
        baseline_argv=FLAG_COVERAGE_PREFILL_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_PREFILL_ARGV,
            "--prefix-hit-rate",
            str(FLAG_COVERAGE_PREFIX_HIT_RATE),
        ),
        field_key="active_tokens",
        # 8 batch * 4096 isl = 32768 uncached prefill tokens at hit_rate=0.
        expected_baseline=FLAG_COVERAGE_PREFILL_BATCH * FLAG_COVERAGE_PREFILL_ISL,
        # 8 batch * 4096 isl * (1 - 0.5 hit_rate) = 16384 uncached tokens.
        expected_modified=round(
            FLAG_COVERAGE_PREFILL_BATCH
            * FLAG_COVERAGE_PREFILL_ISL
            * (1.0 - FLAG_COVERAGE_PREFIX_HIT_RATE)
        ),
    ),
    _FlagCoverageCase(
        case_label="segment-layers",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_BASE_ARGV,
            "--segment-layers",
            str(FLAG_COVERAGE_SEGMENT_LAYERS),
        ),
        field_key="layer_group.feasible",
        expected_baseline=False,
        expected_modified=True,
    ),
    _FlagCoverageCase(
        case_label="layer-groups",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_BASE_ARGV,
            "--layer-groups",
            ",".join(str(group_size) for group_size in FLAG_COVERAGE_LAYER_GROUPS),
        ),
        field_key="layer_group.ops_per_step",
        # One ungrouped segment priced as 3 calls per step when the layout has
        # collectives (1 * 3 = 3).
        expected_baseline=1 * 3,
        # len((30, 30)) = 2 explicit fused layer-group calls for 60 layers.
        expected_modified=len(FLAG_COVERAGE_LAYER_GROUPS),
    ),
    _FlagCoverageCase(
        case_label="dispatch-regime-compiled_xla",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(*FLAG_COVERAGE_BASE_ARGV, "--dispatch-regime", "compiled_xla"),
        field_key="per_op.launch_us",
        # auto dispatch regime defaults launch_us to 0.0 us without traces.
        expected_baseline=0.0,
        # 2 sublayers/layer * 60 layers * 1.0 us compiled_xla p50 = 120.0 us.
        expected_modified=(
            FLAG_COVERAGE_PER_OP_CALLS * constants.COMPILED_XLA_GAP_P50_US
        ),
    ),
    _FlagCoverageCase(
        case_label="dispatch-regime-unfused_eager",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(*FLAG_COVERAGE_BASE_ARGV, "--dispatch-regime", "unfused_eager"),
        field_key="per_op.launch_us",
        # auto dispatch regime defaults launch_us to 0.0 us without traces.
        expected_baseline=0.0,
        # 2 sublayers/layer * 60 layers * 6.0 us unfused_eager = 720.0 us.
        expected_modified=(FLAG_COVERAGE_PER_OP_CALLS * constants.UNFUSED_EAGER_GAP_US),
    ),
    _FlagCoverageCase(
        case_label="op-overhead-us",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_BASE_ARGV,
            "--op-overhead-us",
            f"{FLAG_COVERAGE_OP_OVERHEAD_US:g}",
        ),
        field_key="per_op.launch_us",
        # Default op_overhead_us=0.0 yields 0.0 us launch overhead.
        expected_baseline=0.0,
        # 2 sublayers/layer * 60 layers * 5.0 us op_overhead_us = 600.0 us.
        expected_modified=(FLAG_COVERAGE_PER_OP_CALLS * FLAG_COVERAGE_OP_OVERHEAD_US),
    ),
    _FlagCoverageCase(
        case_label="kv-split",
        baseline_argv=FLAG_COVERAGE_BASE_ARGV,
        modified_argv=(
            *FLAG_COVERAGE_BASE_ARGV,
            "--kv-split",
            str(FLAG_COVERAGE_KV_SPLIT),
        ),
        field_key="hbm_used_gb",
        # (566231040 - 283115520) / 1e9 = 0.28311552 GB saved resident KV.
        expected_delta=FLAG_COVERAGE_SAVED_RESIDENT_KV_GB,
    ),
    _FlagCoverageCase(
        case_label="objective-both",
        baseline_argv=(*FLAG_COVERAGE_BASE_ARGV, "--dcp", "4"),
        modified_argv=(*FLAG_COVERAGE_BASE_ARGV, "--dcp", "4", "--objective", "both"),
        field_key="has_objective_split_flag",
        expected_baseline=False,
        expected_modified=True,
    ),
    _FlagCoverageCase(
        case_label="no-deployment-preset",
        baseline_argv=("--model", FLAG_COVERAGE_MODEL, "--regime-sweep"),
        modified_argv=(
            "--model",
            FLAG_COVERAGE_MODEL,
            "--regime-sweep",
            "--no-deployment-preset",
        ),
        field_key="sweep_source_and_count",
        # 12 default + 1 Spec Verify Saturated + 1 prefill window = 14.
        expected_baseline=(
            "deployment preset",
            EXPECTED_DEFAULT_REGIMES
            + 1
            + len(advisor.DEPLOYMENT_PRESETS[FLAG_COVERAGE_MODEL].prefill_windows),
        ),
        # 12 canonical default regimes when deployment preset is disabled.
        expected_modified=("", EXPECTED_DEFAULT_REGIMES),
    ),
]


def _extract_cli_flag_field(
    argv: tuple[str, ...],
    field_key: str,
    capsys: pytest.CaptureFixture[str],
) -> object:
    """Run CLI with `--json` and extract the named metric for flag-coverage checks."""
    exit_code = advisor.main([*argv, "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    scopes_by_name = (
        {str(scope_entry["scope"]): scope_entry for scope_entry in payload["scopes"]}
        if "scopes" in payload
        else {}
    )
    field_extractors: dict[str, object] = {
        "active_tokens": payload.get("active_tokens"),
        "layer_group.feasible": scopes_by_name.get("layer_group", {}).get("feasible"),
        "layer_group.ops_per_step": scopes_by_name.get("layer_group", {}).get(
            "ops_per_step"
        ),
        "per_op.launch_us": scopes_by_name.get("per_op", {}).get("launch_us"),
        "hbm_used_gb": payload.get("hbm_used_gb"),
        "has_objective_split_flag": "objective_split" in payload.get("flags", ()),
        "sweep_source_and_count": (
            (payload["parallelism"]["source"], len(payload["regimes"]))
            if "parallelism" in payload and "regimes" in payload
            else None
        ),
    }
    if field_key not in field_extractors:
        msg = f"Unknown flag-coverage field key: {field_key!r}"
        raise ValueError(msg)
    return field_extractors[field_key]


@pytest.mark.parametrize(
    "flag_case",
    FLAG_COVERAGE_CASES,
    ids=[case_row.case_label for case_row in FLAG_COVERAGE_CASES],
)
def test_cli_flags_affect_expected_output_fields(
    flag_case: _FlagCoverageCase,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify each covered CLI flag measurably updates its target JSON field."""
    baseline_value = _extract_cli_flag_field(
        flag_case.baseline_argv, flag_case.field_key, capsys
    )
    modified_value = _extract_cli_flag_field(
        flag_case.modified_argv, flag_case.field_key, capsys
    )
    assert baseline_value != modified_value, (
        f"{flag_case.case_label} did not change {flag_case.field_key}"
    )
    if flag_case.expected_delta is not None:
        baseline_gb = specs.scalar_float(baseline_value, "baseline_hbm_used_gb")
        modified_gb = specs.scalar_float(modified_value, "modified_hbm_used_gb")
        # Each hbm_used_gb is rounded to ROUND_GB_DECIMALS (+/-0.5e-3 GB),
        # bounding the difference rounding error to 1e-3 GB.
        hbm_diff_round_tol_gb = 2 * 0.5 * 10 ** (-verdict.ROUND_GB_DECIMALS)
        assert baseline_gb - modified_gb == pytest.approx(
            flag_case.expected_delta, abs=hbm_diff_round_tol_gb
        )
    elif type(flag_case.expected_baseline) is float:
        assert baseline_value == pytest.approx(flag_case.expected_baseline)
        assert modified_value == pytest.approx(flag_case.expected_modified)
    else:
        assert baseline_value == flag_case.expected_baseline
        assert modified_value == flag_case.expected_modified


def test_advise_regimes_preserves_explicit_layout_groups_and_spec_tokens() -> None:
    """Verify explicit `RegimeSweepOptions.layout` preserves groups and spec tokens."""
    explicit_groups = (30, 30)
    explicit_spec_tokens = 5
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            layout=advisor.ParallelLayout(
                tp=8,
                ep=8,
                dcp=4,
                spec_tokens=explicit_spec_tokens,
                layer_groups=explicit_groups,
            )
        ),
    )
    assert sweep.parallelism.layer_groups == explicit_groups
    decode_small = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Small")
    )
    verify_small = next(
        entry for entry in sweep.regimes if entry.label.startswith("Spec Verify Small")
    )
    assert decode_small.workload["layer_groups"] == list(explicit_groups)
    assert verify_small.workload["layer_groups"] == list(explicit_groups)
    assert verify_small.workload["spec_tokens"] == explicit_spec_tokens
    assert f"K={explicit_spec_tokens}" in verify_small.label


def test_preset_prefill_window_ignores_caller_base_context() -> None:
    """Verify `Preset Prefill Window` ignores caller `base_workload.context`."""
    caller_context = 32768
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(context=caller_context)
        ),
    )
    window_entry = next(
        entry
        for entry in sweep.regimes
        if entry.label.startswith("Preset Prefill Window")
    )
    expected_window = advisor.DEPLOYMENT_PRESETS["qwen3.5-397b"].prefill_windows[0]
    assert window_entry.effective_context == expected_window
    assert window_entry.effective_context != caller_context


@pytest.mark.parametrize(
    ("mode_flag", "extra_args", "expected_match"),
    [
        pytest.param(
            "--regime-sweep",
            ["--per-op-step-us", "9500"],
            r"--regime-sweep cannot be combined with --per-op-step-us",
            id="sweep-per-op-step-us",
        ),
        pytest.param(
            "--regime-sweep",
            ["--step-coverage", "0.85"],
            r"--regime-sweep cannot be combined with --step-coverage",
            id="sweep-step-coverage",
        ),
        pytest.param(
            "--search-layer-groups",
            ["--per-op-step-us", "9500"],
            r"--search-layer-groups cannot be combined with --per-op-step-us",
            id="search-layer-groups-per-op-step-us",
        ),
        pytest.param(
            "--search-layer-groups",
            ["--step-coverage", "0.85"],
            r"--search-layer-groups cannot be combined with --step-coverage",
            id="search-layer-groups-step-coverage",
        ),
    ],
)
def test_cli_rejects_calibration_flags_in_sweep_and_layer_group_search(
    mode_flag: str, extra_args: list[str], expected_match: str
) -> None:
    """Verify single-run latency calibration flags fail closed in sweep and search."""
    with pytest.raises(MegakernelConfigError, match=expected_match):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--ep",
                "8",
                mode_flag,
                *extra_args,
            ]
        )


def test_cli_single_run_resolves_ep_like_sweep_and_honors_explicit_ep_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify omitted `--ep` matches sweep EP resolution and `--ep 1` keeps ep=1."""
    assert (
        advisor.main(["--model", "qwen3.5-397b", "--tp", "4", "--dp", "2", "--json"])
        == 0
    )
    derived_payload = json.loads(capsys.readouterr().out)
    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "4",
                "--dp",
                "2",
                "--ep",
                "8",
                "--json",
            ]
        )
        == 0
    )
    explicit_ep8_payload = json.loads(capsys.readouterr().out)
    assert derived_payload == explicit_ep8_payload

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "4",
                "--dp",
                "2",
                "--regime-sweep",
                "--json",
            ]
        )
        == 0
    )
    sweep_payload = json.loads(capsys.readouterr().out)
    sweep_decode_med = next(
        entry
        for entry in sweep_payload["regimes"]
        if entry["label"].startswith("Decode Med")
    )
    expected_ep = 8
    assert sweep_decode_med["workload"]["ep"] == expected_ep
    assert sweep_decode_med["layout"] == "TP4 x DP2 x EP8"
    assert (
        derived_payload["per_token_vmem_bytes"]
        == (sweep_payload["per_token_vmem_bytes"])
    )
    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "4",
                "--dp",
                "2",
                "--context",
                "4096",
                "--json",
            ]
        )
        == 0
    )
    ctx4k_payload = json.loads(capsys.readouterr().out)
    assert (
        ctx4k_payload["metrics"]["step_floor_us"]["value"]
        == sweep_decode_med["step_bound_us"]
    )

    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "4",
                "--dp",
                "2",
                "--ep",
                "1",
                "--json",
            ]
        )
        == 0
    )
    explicit_ep1_payload = json.loads(capsys.readouterr().out)
    assert (
        derived_payload["per_token_vmem_bytes"]
        != (explicit_ep1_payload["per_token_vmem_bytes"])
    )
    assert (
        derived_payload["metrics"]["step_floor_us"]["value"]
        < (explicit_ep1_payload["metrics"]["step_floor_us"]["value"])
    )

    assert advisor.main(["--model", "qwen3.5-397b", "--tp", "8"]) == 0
    derived_text = capsys.readouterr().out
    assert "Derived EP: ep=8" in derived_text

    assert advisor.main(["--model", "qwen3.5-397b", "--tp", "8", "--ep", "1"]) == 0
    explicit_text = capsys.readouterr().out
    assert "Derived EP:" not in explicit_text


def test_cli_auto_parallelism_evaluates_user_workload_and_vmem_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify omitted `--tp` selects an HBM-fitting layout for the user's workload."""
    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--batch",
                "256",
                "--context",
                "131072",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["hbm_fits"] is True

    expected_tp = 32
    expected_dcp = 8
    glm_rec = advisor.recommend_parallelism(
        advisor.resolve_model_profile("glm-5.2"),
        "tpu7x",
        options=advisor.ParallelismSearchOptions(
            phase="verify",
            base_workload=advisor.WorkloadSpec(
                phase="verify",
                batch=64,
                batch_explicit=True,
                spec_tokens=constants.DEFAULT_SPEC_TOKENS,
                vmem_budget_mib=44.0,
            ),
        ),
    )
    assert glm_rec.hbm_used_gb <= glm_rec.hbm_capacity_gb
    assert (glm_rec.tp, glm_rec.dcp) == (expected_tp, expected_dcp)


def test_cli_verify_phase_without_tp_or_spec_tokens_returns_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--phase verify` without `--tp` uses `DEFAULT_SPEC_TOKENS` cleanly."""
    exit_code = advisor.main(["--model", "qwen3.5-397b", "--phase", "verify", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["phase"] == "verify"
    assert payload["active_tokens"] == constants.RECOMMEND_DEFAULT_BATCH * (
        1 + constants.DEFAULT_SPEC_TOKENS
    )
    assert not str(payload["verdict"]).startswith("invalid_config(")


def test_advise_regimes_passes_caller_isl_to_disagg_handoff() -> None:
    """Verify `advise_regimes` forwards `base_workload.isl` to P/D handoff."""
    caller_isl = 1024
    default_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    custom_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(isl=caller_isl)
        ),
    )
    assert default_sweep.disagg_handoff is not None
    assert custom_sweep.disagg_handoff is not None
    assert custom_sweep.disagg_handoff.isl == caller_isl
    assert custom_sweep.disagg_handoff.kv_wire_mb < (
        default_sweep.disagg_handoff.kv_wire_mb
    )


def test_cli_entrypoint_reports_config_errors_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `__main__` exits 2 with `error: ...` while `cli.main` still raises."""
    expected_exit = 2
    for cli_args, expected_prefix in (
        (["--model", "qwen3.5-397b", "--batch", "0"], "error: --batch must be >= 1"),
        (
            ["--model", "qwen3.5-397b", "--tp", "7"],
            "error: Invalid parallelism, layers, or dtype (tp_not_power_of_two)",
        ),
    ):
        monkeypatch.setattr(
            sys, "argv", ["vllm_torchtpu.megakernel.advisor", *cli_args]
        )
        monkeypatch.delitem(
            sys.modules, "vllm_torchtpu.megakernel.advisor.__main__", raising=False
        )
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_module("vllm_torchtpu.megakernel.advisor", run_name="__main__")
        monkeypatch.delitem(
            sys.modules, "vllm_torchtpu.megakernel.advisor.__main__", raising=False
        )
        captured = capsys.readouterr()
        assert exc_info.value.code == expected_exit
        assert "Traceback" not in captured.err
        assert captured.err.strip().startswith(expected_prefix)

    with pytest.raises(MegakernelConfigError, match="tp_not_power_of_two"):
        cli.main(["--model", "qwen3.5-397b", "--tp", "7"])


def test_text_outputs_show_measurements_source_without_new_json_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify single, sweep, and layer-group text name measurements source."""
    meas_file = tmp_path / "ring_meas.json"
    meas_file.write_text(
        json.dumps(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "source": {"kind": "xprof_xplane", "desc": "ring", "file": "ring.pb"},
                "ring_plan": {"dense_slots": 4, "expert_slots": 3},
            }
        ),
        encoding="utf-8",
    )
    expected_marker = "Measurements: xprof_xplane:ring.pb"
    mode_arg_lists = (
        ["--model", "qwen3.5-397b", "--tp", "8", "--ep", "8"],
        ["--model", "qwen3.5-397b", "--regime-sweep"],
        ["--model", "qwen3.5-397b", "--tp", "8", "--ep", "8", "--search-layer-groups"],
    )
    for base_args in mode_arg_lists:
        assert advisor.main(base_args) == 0
        plain_out = capsys.readouterr().out
        assert "Measurements:" not in plain_out

        assert advisor.main([*base_args, "--measurements", str(meas_file)]) == 0
        meas_out = capsys.readouterr().out
        assert expected_marker in meas_out

        assert advisor.main([*base_args, "--json"]) == 0
        plain_json = json.loads(capsys.readouterr().out)
        assert (
            advisor.main([*base_args, "--measurements", str(meas_file), "--json"]) == 0
        )
        meas_json = json.loads(capsys.readouterr().out)
        assert set(meas_json.keys()) == set(plain_json.keys())


def _main_json(
    capsys: pytest.CaptureFixture[str], cli_args: list[str]
) -> dict[str, object]:
    """Run the advisor CLI with `--json` and return the decoded report."""
    assert advisor.main([*cli_args, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_cli_regime_sweep_accepts_dp_wider_than_default_batch(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--regime-sweep --dp` aligns the layout-search batch to `dp`."""
    wide_dp = 2 * constants.RECOMMEND_DEFAULT_BATCH
    sweep = _main_json(
        capsys, ["--model", "qwen3.5-397b", "--regime-sweep", "--dp", str(wide_dp)]
    )
    parallelism = sweep["parallelism"]
    assert isinstance(parallelism, dict)
    assert parallelism["dp"] == wide_dp
    assert parallelism["auto_selected"] is True


def test_cli_mixed_single_run_adds_no_draft_tokens_without_spec_tokens_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--phase mixed` without `--spec-tokens` equals `--spec-tokens 0`."""
    mixed_args = [
        "--model",
        "qwen3.5-397b",
        "--phase",
        "mixed",
        "--chunk-size",
        "256",
        "--tp",
        "8",
        "--ep",
        "8",
    ]
    implicit = _main_json(capsys, mixed_args)
    explicit = _main_json(capsys, [*mixed_args, "--spec-tokens", "0"])
    assert implicit == explicit


def test_cli_auto_parallelism_mixed_honors_explicit_zero_spec_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify the layout search evaluates `--spec-tokens 0` in `mixed` phase."""
    mixed_args = [
        "--model",
        "qwen3.5-397b",
        "--phase",
        "mixed",
        "--batch",
        "128",
        "--chunk-size",
        "1",
    ]
    without_drafts = _main_json(capsys, [*mixed_args, "--spec-tokens", "0"])
    with_drafts = _main_json(capsys, [*mixed_args, "--spec-tokens", "3"])
    pinned = _main_json(capsys, [*mixed_args, "--spec-tokens", "0", "--tp", "8"])
    assert without_drafts == pinned
    assert without_drafts["hbm_used_gb"] != with_drafts["hbm_used_gb"]


def _expected_preset_label(model_slug: str, phase: advisor.Phase) -> str:
    """Build comparable effective layout label from `DEPLOYMENT_PRESETS`."""
    preset = advisor.DEPLOYMENT_PRESETS[model_slug]
    preset_layout = preset.decode if phase in ("decode", "verify") else preset.prefill
    preset_workload = specs.WorkloadSpec(
        phase=phase,
        tp=preset_layout.tp,
        ep=preset_layout.ep,
        dp=preset_layout.dp,
        pp=preset_layout.pp,
        dcp=preset_layout.dcp,
        pcp=preset_layout.pcp,
    )
    return vmem.format_effective_layout_label(preset_workload)


def _recommended_scope_step_bound_us(payload: Mapping[str, object]) -> float:
    """Return `step_bound_us` for `payload['recommended_scope']` from `scopes`."""
    rec_scope = payload["recommended_scope"]
    scopes = payload["scopes"]
    assert isinstance(scopes, list)
    for item in scopes:
        if isinstance(item, dict) and item.get("scope") == rec_scope:
            return specs.scalar_float(item["step_bound_us"], "step_bound_us")
    msg = f"Missing recommended scope {rec_scope!r} in JSON scopes"
    raise AssertionError(msg)


@pytest.mark.parametrize(
    (
        "cli_args",
        "expected_layout_and_source",
        "preset_ref",
        "derived_ep_marker",
    ),
    [
        pytest.param(
            ["--model", "kimi-k3", "--chip", "tpu7x"],
            ("TP32 x EP32 x DCP32", "auto-recommended"),
            None,
            "Derived EP: ep=32 (--ep omitted)",
            id="kimi-k3-auto",
        ),
        pytest.param(
            ["--model", "kimi-k3", "--chip", "tpu7x", "--tp", "32"],
            ("TP32 x EP32", "user-specified, EP derived"),
            None,
            "Derived EP: ep=32 (--ep omitted)",
            id="kimi-k3-derived-ep",
        ),
        pytest.param(
            [
                "--model",
                "glm-5.2",
                "--chip",
                "tpu7x",
                "--tp",
                "16",
                "--ep",
                "1",
                "--dcp",
                "8",
            ],
            ("TP16 x DCP8", "user-specified"),
            None,
            None,
            id="glm-5.2-explicit",
        ),
    ],
)
def test_cli_single_run_prints_and_serializes_layout(
    capsys: pytest.CaptureFixture[str],
    cli_args: list[str],
    expected_layout_and_source: tuple[str, str],
    preset_ref: tuple[str, advisor.Phase] | None,
    derived_ep_marker: str | None,
) -> None:
    """Verify single-run text prints `Layout:` under `Model:` and JSON matches."""
    expected_layout, expected_source = expected_layout_and_source
    assert advisor.main(cli_args) == 0
    text_out = capsys.readouterr().out
    lines = text_out.splitlines()
    assert lines[0].startswith("Model: ")
    if preset_ref is not None:
        preset_slug, phase = preset_ref
        role = "decode" if phase in ("decode", "verify") else "prefill"
        expected_note = (
            f"{expected_source}; {role} preset: "
            f"{_expected_preset_label(preset_slug, phase)}"
        )
    else:
        expected_note = expected_source
    assert lines[1] == f"Layout: {expected_layout} ({expected_note})"
    if derived_ep_marker is not None:
        assert derived_ep_marker in text_out

    payload = _main_json(capsys, cli_args)
    assert payload["layout"] == expected_layout


def test_format_advisor_summary_omits_empty_layout_source() -> None:
    """Verify `format_advisor_summary` omits source parentheses when empty."""
    report = advisor.advise(
        "glm-5.2",
        advisor.WorkloadSpec(tp=16, ep=1, dcp=8),
        "tpu7x",
    )
    lines = advisor.format_advisor_summary(report).splitlines()
    assert lines[0].startswith("Model: ")
    assert lines[1] == "Layout: TP16 x DCP8"


def test_format_advisor_summary_omits_empty_layout_line() -> None:
    """Verify `format_advisor_summary` omits `Layout:` when `report.layout` is empty."""
    report = dataclasses.replace(
        advisor.advise(
            "glm-5.2",
            advisor.WorkloadSpec(tp=16, ep=1, dcp=8),
            "tpu7x",
        ),
        layout="",
    )
    lines = advisor.format_advisor_summary(
        report, layout_source="user-specified"
    ).splitlines()
    assert lines[0].startswith("Model: ")
    assert lines[1].startswith("Recommended: ")
    assert not any(line.startswith("Layout:") for line in lines)


@pytest.mark.parametrize(
    ("candidate_args", "equivalent_args", "expected_layout", "expected_source"),
    [
        pytest.param(
            [
                "--model",
                "qwen3.5-397b",
                "--chip",
                "tpu7x",
                "--phase",
                "decode",
                "--tp",
                "1",
                "--ep",
                "8",
                "--dcp",
                "8",
            ],
            [
                "--model",
                "qwen3.5-397b",
                "--chip",
                "tpu7x",
                "--phase",
                "decode",
                "--tp",
                "8",
                "--ep",
                "8",
                "--dcp",
                "8",
            ],
            "TP8 x EP8 x DCP8",
            "user-specified",
            id="decode-promotes-dcp-to-tp",
        ),
    ],
)
def test_decode_effective_layout_matches_equivalent_explicit_command(
    capsys: pytest.CaptureFixture[str],
    candidate_args: list[str],
    equivalent_args: list[str],
    expected_layout: str,
    expected_source: str,
) -> None:
    """Verify decode `Layout:` reflects priced `effective_tp` and `effective_pcp`."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    t7 = resolve_chip_spec("tpu7x")
    pcp4_rep = advisor.advise(
        qwen, specs.WorkloadSpec(phase="decode", tp=8, ep=8, pcp=4), t7
    )
    pcp1_rep = advisor.advise(
        qwen, specs.WorkloadSpec(phase="decode", tp=8, ep=8, pcp=1), t7
    )
    assert pcp4_rep.recommended_scope == pcp1_rep.recommended_scope
    assert pcp4_rep.metrics["step_floor_us"] == pcp1_rep.metrics["step_floor_us"]

    assert advisor.main(candidate_args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"Layout: {expected_layout} ({expected_source})"

    cand_payload = _main_json(capsys, candidate_args)
    equiv_payload = _main_json(capsys, equivalent_args)
    assert cand_payload["layout"] == expected_layout
    assert cand_payload["layout"] == equiv_payload["layout"]
    assert cand_payload["recommended_scope"] == equiv_payload["recommended_scope"]
    assert _recommended_scope_step_bound_us(
        cand_payload
    ) == _recommended_scope_step_bound_us(equiv_payload)


@pytest.mark.parametrize(
    ("cli_args", "expected_layout", "expected_source", "derived_ep_marker"),
    [
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--tp", "8", "--ep", "8"],
            "TP8 x EP8",
            "user-specified",
            None,
            id="tp-and-ep-explicit",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--tp", "8"],
            "TP8 x EP8",
            "user-specified, EP derived",
            "Derived EP: ep=8 (--ep omitted)",
            id="tp-explicit-ep-derived",
        ),
    ],
)
def test_cli_layout_source_notes_user_specified_and_ep_derived(
    capsys: pytest.CaptureFixture[str],
    cli_args: list[str],
    expected_layout: str,
    expected_source: str,
    derived_ep_marker: str | None,
) -> None:
    """Verify `user-specified` vs `user-specified, EP derived` source annotations."""
    assert advisor.main(cli_args) == 0
    text_out = capsys.readouterr().out
    lines = text_out.splitlines()
    assert lines[1] == f"Layout: {expected_layout} ({expected_source})"
    if derived_ep_marker is not None:
        assert derived_ep_marker in text_out


def test_layout_source_user_specified_when_model_has_no_experts() -> None:
    """Verify `--tp` without `--ep` on a dense model prints plain `user-specified`."""
    parsed = advisor.build_parser().parse_args(["--model", "qwen3.5-397b", "--tp", "8"])
    dense_profile = dataclasses.replace(
        advisor.resolve_model_profile("qwen3.5-397b"),
        num_experts=0,
        num_moe_layers=0,
    )
    workload = specs.WorkloadSpec(tp=8)
    assert (
        cli._format_single_layout_source(parsed, dense_profile, workload, "TP8")
        == "user-specified"
    )


@pytest.mark.parametrize(
    ("model_slug", "extra_args", "phase", "expected_role"),
    [
        pytest.param("glm-5.2", [], "decode", "decode", id="glm-5.2-decode"),
        pytest.param("qwen3.5-397b", [], "decode", "decode", id="qwen3.5-397b-decode"),
        pytest.param(
            "kimi-k3",
            ["--phase", "prefill", "--batch", "1", "--isl", "512"],
            "prefill",
            "prefill",
            id="kimi-k3-prefill",
        ),
    ],
)
def test_cli_auto_recommended_preset_hints_across_shipped_presets(
    capsys: pytest.CaptureFixture[str],
    model_slug: str,
    extra_args: list[str],
    phase: advisor.Phase,
    expected_role: str,
) -> None:
    """Verify auto-recommended runs append differing preset layout hints."""
    cli_args = ["--model", model_slug, "--chip", "tpu7x", *extra_args]
    assert advisor.main(cli_args) == 0
    lines = capsys.readouterr().out.splitlines()
    payload = _main_json(capsys, cli_args)
    expected_preset = _expected_preset_label(model_slug, phase)
    assert (
        lines[1] == f"Layout: {payload['layout']} (auto-recommended; "
        f"{expected_role} preset: {expected_preset})"
    )


@pytest.mark.parametrize(
    "cli_args",
    [
        pytest.param(
            ["--model", "kimi-k3", "--chip", "tpu7x"],
            id="kimi-k3-decode-matches-preset",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--dcp", "4"],
            id="decode-matches-preset",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--chip", "tpu7x", "--phase", "mixed"],
            id="mixed-phase-no-hint",
        ),
    ],
)
def test_cli_auto_recommended_omits_preset_hint_when_matching_or_mixed(
    capsys: pytest.CaptureFixture[str],
    cli_args: list[str],
) -> None:
    """Verify auto-recommended omits preset hint when labels match or phase is mixed."""
    assert advisor.main(cli_args) == 0
    lines = capsys.readouterr().out.splitlines()
    payload = _main_json(capsys, cli_args)
    assert lines[1] == f"Layout: {payload['layout']} (auto-recommended)"


def test_compare_parallelism_rows_omit_fastest_scope_keep_recommended() -> None:
    """Verify comparison rows drop `fastest_scope` while keeping `recommended_scope`."""
    result = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        [
            advisor.ParallelLayout(tp=8, ep=8),
            advisor.ParallelLayout(tp=8, ep=8, dcp=4),
        ],
        chip="tpu7x",
    )
    rows = result["candidates"]
    assert isinstance(rows, list)
    assert rows
    for row in rows:
        assert isinstance(row, dict)
        assert "fastest_scope" not in row
        assert "recommended_scope" in row


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_single_run_layout_matches_default_sweep_regimes(model_slug: str) -> None:
    """Verify single-run `advise().layout` matches each default sweep `entry.layout`."""
    profile = advisor.resolve_model_profile(model_slug)
    sweep = advisor.advise_regimes(profile, "tpu7x")
    assert sweep.regimes
    for entry in sweep.regimes:
        regime_workload = _rebuild_sweep_workload(entry.workload)
        single_report = advisor.advise(profile, regime_workload, "tpu7x")
        assert single_report.layout == entry.layout, entry.label


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_json_payloads_omit_duplicate_fields_and_keep_canonical(
    capsys: pytest.CaptureFixture[str],
    model_slug: str,
) -> None:
    """Verify single-run and sweep JSON drop duplicate keys and keep canonical ones."""
    removed_common = ("fastest_scope", "fastest_verdict", "evidence")
    canonical_keys = (
        "layout",
        "recommended_scope",
        "verdict",
        "core_support",
        "core_blockers",
    )

    single_payload = _main_json(capsys, ["--model", model_slug, "--chip", "tpu7x"])
    for key in removed_common:
        assert key not in single_payload
    for key in canonical_keys:
        assert key in single_payload

    sweep_payload = _main_json(
        capsys, ["--model", model_slug, "--chip", "tpu7x", "--regime-sweep"]
    )
    regimes = sweep_payload["regimes"]
    assert isinstance(regimes, list)
    assert regimes
    for entry in regimes:
        assert isinstance(entry, dict)
        for key in (*removed_common, "blockers"):
            assert key not in entry
        for key in canonical_keys:
            assert key in entry


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_tailoring_guide_rule2_avoids_single_pass_claim_when_ceilings_match(
    model_slug: str,
) -> None:
    """Verify Rule 2 states multi-pass tiling when single_layer matches ref ceiling."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    ref_entry = find_regime_by_label_prefix(sweep)
    single_layer_scope = next(
        scope_dict
        for scope_dict in ref_entry.scopes
        if scope_dict.get("scope") == "single_layer"
    )
    single_layer_max = specs.scalar_int(
        single_layer_scope["max_vmem_tokens"], "max_vmem_tokens"
    )
    assert single_layer_max <= sweep.max_vmem_tokens

    rule_two = sweep.tailoring_guide[1]
    assert "fit a single pass" not in rule_two
    assert "exceeds the single-pass on-chip scratchpad ceiling" in rule_two
    assert (
        f"max_vmem_tokens={sweep.max_vmem_tokens} "
        f"for both {sweep.vmem_reference_scope} and single_layer" in rule_two
    )
    assert "multi-pass tiling" in rule_two
    assert "per_op" in rule_two


def test_tailoring_guide_rule2_scopes_bounded_single_pass_with_headroom() -> None:
    """Verify Rule 2 limits single-pass claim to `397 < T <= 414` with headroom."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_fit_headroom=True)
        ),
    )
    ref_entry = find_regime_by_label_prefix(sweep)
    single_layer_scope = next(
        scope_dict
        for scope_dict in ref_entry.scopes
        if scope_dict.get("scope") == "single_layer"
    )
    single_layer_max = specs.scalar_int(
        single_layer_scope["max_vmem_tokens"], "max_vmem_tokens"
    )
    assert sweep.max_vmem_tokens == 397
    assert single_layer_max == 414
    expected_ridge_tokens = 7532
    assert sweep.ridge_tokens == expected_ridge_tokens
    rule_two = sweep.tailoring_guide[1]
    assert f"(397 < T <= {sweep.ridge_tokens} tokens)" in rule_two
    assert (
        "use scope='single_layer' for 397 < T <= 414 so activations fit a single pass"
        in rule_two
    )
    assert "for T > 414, use multi-pass tiling or scope='per_op'" in rule_two
    assert "'layer_group'" not in rule_two


def test_tailoring_guide_rule2_handles_compute_saturated_and_unequal_ceilings() -> None:
    """Verify Rule 2 handles `max_tokens >= ridge_tokens` and `single_layer < ref`."""
    dense_profile = models.finalize_model_profile(
        advisor.ModelProfile(
            name="dense-compute-sat-gqa",
            num_layers=8,
            hidden_size=4096,
            intermediate_size=14336,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
            weight_dtype="fp8",
            kv_dtype="fp8",
        )
    )
    sat_sweep = advisor.advise_regimes(
        dense_profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8),
    )
    expected_vmem_tokens, expected_ridge = 607, 311
    assert sat_sweep.max_vmem_tokens == expected_vmem_tokens
    assert sat_sweep.ridge_tokens == expected_ridge
    sat_rule_two = sat_sweep.tailoring_guide[1]
    assert "(T > 607 tokens, past T_ridge=311)" in sat_rule_two
    assert "compute saturates before the on-chip scratchpad fills" in sat_rule_two
    assert "max_vmem_tokens=607 for both whole_step and single_layer" in sat_rule_two

    ring_1x1_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                ring_plan=specs.RingPlan(
                    dense_slots=1,
                    expert_slots=1,
                    dense_slot_bytes=2 << 20,
                    expert_slot_bytes=1 << 20,
                )
            )
        ),
    )
    assert ring_1x1_sweep.max_vmem_tokens == 440
    ring_rule_two = ring_1x1_sweep.tailoring_guide[1]
    assert "for whole_step; single_layer max_vmem_tokens=414" in ring_rule_two
    assert "for both" not in ring_rule_two


def _assert_sweep_header_and_rule1(
    profile_or_slug: advisor.ModelProfile | str,
    *,
    expect_adaptive: bool,
) -> None:
    """Assert sweep header and Rule 1 track adaptive-ring vs fixed-slot budgets."""
    sweep = advisor.advise_regimes(profile_or_slug, "tpu7x")
    min_static_mib = sweep.vmem_min_static_mib
    assert min_static_mib is not None

    table = advisor.format_regime_table(sweep)
    header_line = next(
        line
        for line in table.splitlines()
        if line.startswith("Ideal-kernel VMEM ceiling (")
    )
    fit_match = re.search(r"fit=([0-9]+(?:\.[0-9]+)?) MiB", header_line)
    assert fit_match is not None
    fit_mib = float(fit_match.group(1))
    rule_one = sweep.tailoring_guide[0]

    if expect_adaptive:
        assert sweep.vmem_static_mib > min_static_mib
        assert (
            f"({sweep.vmem_reference_scope}, min {sweep.dma_buffers}-slot DMA):"
            in header_line
        )
        assert f"low-batch static={sweep.vmem_static_mib:.2f} MiB" in header_line
        assert (
            f"min {sweep.dma_buffers}-slot static={min_static_mib:.2f} MiB"
            in header_line
        )
        min_match = re.search(
            rf"min {sweep.dma_buffers}-slot static=([0-9]+(?:\.[0-9]+)?) MiB",
            header_line,
        )
        assert min_match is not None
        parsed_static_mib = float(min_match.group(1))
        assert f"{sweep.dma_buffers}-slot weight staging" not in rule_one
        assert "adaptive weight ring" in rule_one
        assert f"{sweep.vmem_static_mib:.1f} MiB" in rule_one
        assert f"{min_static_mib:.1f} MiB" in rule_one
    else:
        assert sweep.vmem_reference_scope in ("layer_group", "single_layer")
        assert math.isclose(sweep.vmem_static_mib, min_static_mib, abs_tol=1e-6)
        assert (
            f"({sweep.vmem_reference_scope}, {sweep.dma_buffers}-slot DMA):"
            in header_line
        )
        assert "low-batch static=" not in header_line
        assert f"static={sweep.vmem_static_mib:.2f} MiB" in header_line
        static_match = re.search(r"static=([0-9]+(?:\.[0-9]+)?) MiB", header_line)
        assert static_match is not None
        parsed_static_mib = float(static_match.group(1))
        assert "adaptive weight ring" not in rule_one
        assert (
            f"{sweep.vmem_static_mib:.1f} MiB {sweep.dma_buffers}-slot weight staging"
            in rule_one
        )

    expected_tokens = (
        int(fit_mib * (1 << 20)) - int(parsed_static_mib * (1 << 20))
    ) // sweep.per_token_vmem_bytes
    assert expected_tokens == sweep.max_vmem_tokens


@pytest.mark.parametrize("model_slug", sorted(models.MODEL_PRESETS))
def test_sweep_header_and_rule1_distinguish_adaptive_ring_from_min_static(
    model_slug: str,
) -> None:
    """Verify header and Rule 1 track adaptive-ring vs fixed-slot static budgets."""
    profile = advisor.resolve_model_profile(model_slug)
    expect_adaptive = not any(not table.hbm_resident for table in profile.host_tables)
    _assert_sweep_header_and_rule1(profile, expect_adaptive=expect_adaptive)


def test_sweep_header_and_rule1_offloaded_host_table_fixed_slot() -> None:
    """Verify offloaded host-table profiles exercise fixed-slot header and Rule 1."""
    offloaded_prof = build_host_table_profile(
        "offload-fixed-slot",
        num_layers=8,
        host_tables=(build_engram_host_table(),),
    )
    _assert_sweep_header_and_rule1(offloaded_prof, expect_adaptive=False)


def test_sweep_header_keeps_min_static_when_regimes_empty() -> None:
    """Verify header reads `vmem_min_static_mib` directly even with empty regimes."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    table = advisor.format_regime_table(dataclasses.replace(sweep, regimes=()))
    assert "low-batch static=39.00 MiB, min 2-slot static=7.00 MiB" in table


@pytest.mark.parametrize(
    ("model_slug", "workload", "measurements", "expected"),
    [
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(vmem_fit_headroom=True),
            None,
            (397, 41.0, 9.0, True),
            id="qwen-headroom-adaptive",
        ),
        pytest.param(
            "glm-5.2",
            advisor.WorkloadSpec(vmem_budget_mib=12.0, vmem_fit_headroom=True),
            None,
            (20, 8.625, 8.625, False),
            id="glm-tight-fit-headroom-fixed",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(
                ring_plan=specs.RingPlan(
                    dense_slots=4,
                    expert_slots=4,
                    dense_slot_bytes=2 << 20,
                    expert_slot_bytes=1 << 20,
                )
            ),
            None,
            (363, 13.0, 13.0, False),
            id="qwen-fixed-4x4-ring-plan",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(),
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "source": {"kind": "xprof_xplane", "desc": "ring", "file": "ring.pb"},
                "ring_plan": {"dense_slots": 4, "expert_slots": 4},
            },
            (363, 13.0, 13.0, False),
            id="qwen-fixed-4x4-measurements-ring-plan",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(dma_buffers=3),
            None,
            (389, 42.0, 10.0, True),
            id="qwen-dma-3-adaptive",
        ),
    ],
)
def test_sweep_header_and_rule1_use_exact_scope_min_static(
    model_slug: str,
    workload: advisor.WorkloadSpec,
    measurements: Mapping[str, object] | None,
    expected: tuple[int, float, float, bool],
) -> None:
    """Verify header and Rule 1 reflect exact scope `min_static_vmem_bytes`."""
    (
        expected_max_tokens,
        expected_static_mib,
        expected_min_static_mib,
        expected_adaptive,
    ) = expected
    sweep = advisor.advise_regimes(
        model_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=workload,
            measurements=measurements,
        ),
    )
    assert sweep.max_vmem_tokens == expected_max_tokens
    assert sweep.vmem_static_mib == pytest.approx(expected_static_mib, abs=1e-3)
    assert sweep.vmem_min_static_mib == pytest.approx(expected_min_static_mib, abs=1e-3)

    table = advisor.format_regime_table(sweep)
    header_line = next(
        line
        for line in table.splitlines()
        if line.startswith("Ideal-kernel VMEM ceiling (")
    )
    rule_one = sweep.tailoring_guide[0]
    if expected_adaptive:
        assert (
            f"({sweep.vmem_reference_scope}, min {sweep.dma_buffers}-slot DMA):"
            in header_line
        )
        assert f"low-batch static={sweep.vmem_static_mib:.2f} MiB" in header_line
        assert (
            f"min {sweep.dma_buffers}-slot static={expected_min_static_mib:.2f} MiB"
            in header_line
        )
        assert "adaptive weight ring" in rule_one
        assert (
            f"shrinking to {expected_min_static_mib:.1f} MiB "
            f"at {sweep.dma_buffers}-slot floor" in rule_one
        )
    else:
        assert (
            f"({sweep.vmem_reference_scope}, {sweep.dma_buffers}-slot DMA):"
            in header_line
        )
        assert f"static={sweep.vmem_static_mib:.2f} MiB" in header_line
        assert "low-batch static=" not in header_line
        assert f"min {sweep.dma_buffers}-slot" not in header_line
        assert "min 2-slot static=7.00 MiB" not in header_line
        assert "adaptive weight ring" not in rule_one
        assert f"{sweep.dma_buffers}-slot weight staging" in rule_one


def test_vmem_min_static_mib_is_present_on_python_models_and_stripped_from_json() -> (
    None
):
    """Verify `vmem_min_static_mib` stays internal and never leaks into `.to_dict()`."""
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(tp=8, ep=8),
        "tpu7x",
    )
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    assert sweep.vmem_min_static_mib is not None
    assert all(scope_est.vmem_min_static_mib is not None for scope_est in report.scopes)

    def _contains_key(obj: object, target_key: str) -> bool:
        """Return True when nested mappings or sequences contain `target_key`."""
        if isinstance(obj, dict):
            return target_key in obj or any(
                _contains_key(val, target_key) for val in obj.values()
            )
        if isinstance(obj, (list, tuple)):
            return any(_contains_key(item, target_key) for item in obj)
        return False

    assert not _contains_key(report.to_dict(), "vmem_min_static_mib")
    assert not _contains_key(
        find_regime_by_label_prefix(sweep).to_dict(),
        "vmem_min_static_mib",
    )
    assert not _contains_key(sweep.to_dict(), "vmem_min_static_mib")
    for entry in sweep.regimes:
        assert not _contains_key(entry.scopes, "vmem_min_static_mib")


@pytest.mark.parametrize(
    ("vmem_budget_mib", "expected_scope"),
    [
        pytest.param(6.5, "single_layer", id="single-layer-fallback"),
        pytest.param(8.0, "whole_step", id="whole-step-at-2-slot-floor"),
    ],
)
def test_sweep_header_and_rule1_keep_fixed_slot_label_when_ring_at_floor(
    vmem_budget_mib: float,
    expected_scope: advisor.FusionScope,
) -> None:
    """Verify non-expanding sweeps keep plain fixed-slot DMA and staging labels."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_budget_mib=vmem_budget_mib)
        ),
    )
    assert sweep.vmem_reference_scope == expected_scope
    table = advisor.format_regime_table(sweep)
    header_line = next(
        line
        for line in table.splitlines()
        if line.startswith("Ideal-kernel VMEM ceiling (")
    )
    assert f"({expected_scope}, {sweep.dma_buffers}-slot DMA):" in header_line
    assert f"static={sweep.vmem_static_mib:.2f} MiB" in header_line
    assert "low-batch static=" not in header_line
    assert "min 2-slot static=" not in header_line
    assert "adaptive weight ring" not in sweep.tailoring_guide[0]
    assert f"{sweep.dma_buffers}-slot weight staging" in sweep.tailoring_guide[0]


def test_kimi_k3_prefill_preset_uses_tp4_ep32_pcp8_mesh() -> None:
    """Verify Kimi-K3 prefill preset uses TP4 x EP32 x PCP8 (32 cores / 16 chips)."""
    k3_preset = advisor.DEPLOYMENT_PRESETS["kimi-k3"]
    assert (k3_preset.prefill.tp, k3_preset.prefill.ep, k3_preset.prefill.pcp) == (
        4,
        32,
        8,
    )
    assert "TP4 x EP32 x PCP8 prefill" in k3_preset.source

    sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.label() == "TP4 x EP32 x PCP8"
    prefill_entry = next(
        entry
        for entry in sweep.regimes
        if entry.label == "Preset Prefill Window (W=2048)"
    )
    assert prefill_entry.layout == "TP4 x EP32 x PCP8"
    assert prefill_entry.active_tokens == 2048 // 8


def test_moe_tie_break_prefers_grouped_on_chip_at_high_batch_and_in_sweep() -> None:
    """Verify exact MoE tie-breaking selects grouped_on_chip when tiles match."""
    for slug, wl_hi, wl_lo in (
        (
            "glm-5.2",
            advisor.WorkloadSpec(phase="decode", tp=16, ep=16, dcp=8, batch=64),
            advisor.WorkloadSpec(phase="decode", tp=16, ep=16, dcp=8, batch=16),
        ),
        (
            "kimi-k3",
            advisor.WorkloadSpec(phase="decode", tp=32, ep=32, dcp=32, batch=64),
            advisor.WorkloadSpec(phase="decode", tp=32, ep=32, dcp=32, batch=16),
        ),
    ):
        hi_report = advisor.advise(slug, wl_hi, "tpu7x")
        hi_grouped = advisor.advise(
            slug,
            dataclasses.replace(
                wl_hi, moe_mode="grouped_on_chip", moe_mode_explicit=True
            ),
            "tpu7x",
        )
        hi_masked = advisor.advise(
            slug,
            dataclasses.replace(
                wl_hi, moe_mode="masked_on_chip", moe_mode_explicit=True
            ),
            "tpu7x",
        )
        assert hi_report.recommended_moe_mode == "grouped_on_chip"
        assert hi_report.per_token_vmem_bytes == hi_grouped.per_token_vmem_bytes
        assert hi_report.per_token_vmem_bytes < hi_masked.per_token_vmem_bytes

        lo_report = advisor.advise(slug, wl_lo, "tpu7x")
        lo_masked = advisor.advise(
            slug,
            dataclasses.replace(
                wl_lo, moe_mode="masked_on_chip", moe_mode_explicit=True
            ),
            "tpu7x",
        )
        assert lo_report.recommended_moe_mode == "masked_on_chip"
        assert lo_report.per_token_vmem_bytes == lo_masked.per_token_vmem_bytes

    glm_bf16 = advisor.resolve_model_profile("glm-5.2", expert_dtype="bf16")
    glm_sweep_b16 = advisor.advise_regimes(
        glm_bf16,
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=16, ep=16, dcp=8),
    )
    glm_ref = find_regime_by_label_prefix(glm_sweep_b16)
    assert glm_ref.recommended_moe_mode == "grouped_on_chip"
    glm_direct_grouped = advisor.advise(
        glm_bf16,
        advisor.WorkloadSpec(
            phase="decode",
            tp=16,
            ep=16,
            dcp=8,
            batch=16,
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    glm_direct_masked = advisor.advise(
        glm_bf16,
        advisor.WorkloadSpec(
            phase="decode",
            tp=16,
            ep=16,
            dcp=8,
            batch=16,
            moe_mode="masked_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    assert glm_sweep_b16.per_token_vmem_bytes == glm_direct_grouped.per_token_vmem_bytes
    assert glm_sweep_b16.per_token_vmem_bytes < glm_direct_masked.per_token_vmem_bytes


def test_cli_regime_sweep_tp1_ep8_dcp8_promotes_effective_tp_without_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--regime-sweep --tp 1 --ep 8 --dcp 8` promotes decode TP cleanly."""
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--regime-sweep",
            "--tp",
            "1",
            "--ep",
            "8",
            "--dcp",
            "8",
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Decode Parallelism: TP8 x EP8 x DCP8" in stdout
    assert "Sublayer meshes: decode Attn: TP8 x DCP8" in stdout
    assert "Long Prefill (B=1, T=4096)           | TP8 x EP8" in stdout


def test_pinned_masked_moe_mode_keeps_masked_vmem_in_sweep_and_order_free() -> None:
    """Verify explicit masked_on_chip pins sweep VMEM and unpinned choice matches."""
    glm_bf16 = advisor.resolve_model_profile("glm-5.2", expert_dtype="bf16")
    pinned_sweep = advisor.advise_regimes(
        glm_bf16,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=16,
            ep=16,
            dcp=8,
            base_workload=specs.WorkloadSpec(
                moe_mode="masked_on_chip", moe_mode_explicit=True
            ),
        ),
    )
    direct_pinned = advisor.advise(
        glm_bf16,
        specs.WorkloadSpec(
            phase="decode",
            batch=16,
            tp=16,
            ep=16,
            dcp=8,
            moe_mode="masked_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    expected_bytes, expected_tokens = 190464, 264
    assert pinned_sweep.per_token_vmem_bytes == direct_pinned.per_token_vmem_bytes
    assert pinned_sweep.per_token_vmem_bytes == expected_bytes
    assert pinned_sweep.max_vmem_tokens == expected_tokens
    inherited_modes = {
        entry.recommended_moe_mode
        for entry in pinned_sweep.regimes
        if entry.label.startswith(
            ("Decode Small", "Decode Low", "Decode Med", "Spec Verify Small")
        )
    }
    assert inherited_modes == {"masked_on_chip"}

    unpinned_grouped = advisor.advise_regimes(
        glm_bf16,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=16,
            ep=16,
            dcp=8,
            base_workload=specs.WorkloadSpec(
                moe_mode="grouped_on_chip", moe_mode_explicit=False
            ),
        ),
    )
    unpinned_masked = advisor.advise_regimes(
        glm_bf16,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=16,
            ep=16,
            dcp=8,
            base_workload=specs.WorkloadSpec(
                moe_mode="masked_on_chip", moe_mode_explicit=False
            ),
        ),
    )
    assert unpinned_grouped.per_token_vmem_bytes == unpinned_masked.per_token_vmem_bytes
    assert unpinned_grouped.max_vmem_tokens == unpinned_masked.max_vmem_tokens
    assert [entry.recommended_moe_mode for entry in unpinned_grouped.regimes] == [
        entry.recommended_moe_mode for entry in unpinned_masked.regimes
    ]

    for batch_size in (16, 64):
        report_from_grouped = advisor.advise(
            glm_bf16,
            specs.WorkloadSpec(
                phase="decode",
                batch=batch_size,
                tp=16,
                ep=16,
                dcp=8,
                moe_mode="grouped_on_chip",
                moe_mode_explicit=False,
            ),
            "tpu7x",
        )
        report_from_masked = advisor.advise(
            glm_bf16,
            specs.WorkloadSpec(
                phase="decode",
                batch=batch_size,
                tp=16,
                ep=16,
                dcp=8,
                moe_mode="masked_on_chip",
                moe_mode_explicit=False,
            ),
            "tpu7x",
        )
        assert (
            report_from_grouped.recommended_moe_mode
            == report_from_masked.recommended_moe_mode
        )
        assert (
            report_from_grouped.per_token_vmem_bytes
            == report_from_masked.per_token_vmem_bytes
        )


def test_pp_sweep_displays_stage_and_e2e_floors_with_legend_note() -> None:
    """Verify PP>1 sweep formats 1-stage and E2E pipeline floors with a table note."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=1, ep=1, pp=8),
    )
    rendered = text_format.format_regime_table(sweep)
    assert (
        "PP>1 rows list 1-stage floor in the table; see E2E Pipeline Floor in "
        "Investment Triage and metrics['step_floor_us'] for full-pipeline step latency."
        in rendered
    )
    triage_lines = [
        line for line in rendered.splitlines() if "E2E Pipeline Floor=[" in line
    ]
    assert len(triage_lines) == len(sweep.regimes)
    for line in triage_lines:
        assert "1-Stage Peak Floor Band=[" in line


def test_regime_sweep_tp1_dcp_rejects_explicit_pcp_gt_1() -> None:
    """Verify sweep shorthand rejects tp=1 with dcp>1 when explicit pcp>1."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    with pytest.raises(MegakernelConfigError, match="tp=1 shorthand with dcp > 1"):
        advisor.advise_regimes(
            profile,
            chip,
            options=advisor.RegimeSweepOptions(tp=1, ep=8, dcp=8, pcp=2),
        )


def test_single_run_tp1_dcp_derives_ep_matching_sweep(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify single-run --tp 1 --dcp 8 derives EP from promoted TP matching sweep."""
    rc = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "1",
            "--dcp",
            "8",
            "--json",
            "-",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["layout"] == "TP8 x EP8 x DCP8"


def test_text_format_microbatch_sweep_avoids_stage_labels() -> None:
    """Verify PP=1 microbatch sweeps print 1-Microbatch labels instead of 1-Stage."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(
        profile,
        chip,
        options=advisor.RegimeSweepOptions(
            tp=8,
            ep=8,
            base_workload=advisor.WorkloadSpec(microbatches=4),
        ),
    )
    text = advisor.format_regime_table(sweep)
    assert "1-Microbatch Peak Floor Band" in text
    assert "E2E Microbatch Floor" in text
    assert "PP>1 rows list 1-stage floor" not in text


def test_step_floor_kind_formats_without_stage_substring() -> None:
    """Verify summary and sweep use typed step_floor_kind, not source text."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    pp_report = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=4, context=4096, tp=1, ep=1, pp=8),
        chip,
    )
    assert pp_report.step_floor_kind == "pipeline"
    orig_metric = pp_report.metrics["step_floor_us"]
    reworded_metrics: dict[str, specs.ProvenanceMetric] = {
        **pp_report.metrics,
        "step_floor_us": specs.ProvenanceMetric(
            value=orig_metric["value"],
            unit=orig_metric["unit"],
            tag=orig_metric["tag"],
            source="reworded pipeline floor without the legacy token",
            band=orig_metric["band"],
        ),
    }
    reworded_report = dataclasses.replace(pp_report, metrics=reworded_metrics)
    summary = advisor.format_advisor_summary(reworded_report)
    assert "End-to-End Pipeline Step Floor" in summary
    assert "(scope lines above are 1 stage)" in summary

    pp_sweep = advisor.advise_regimes(
        profile,
        chip,
        options=advisor.RegimeSweepOptions(tp=1, ep=1, pp=8),
    )
    assert all(entry.step_floor_kind == "pipeline" for entry in pp_sweep.regimes)
    reworded_entries = tuple(
        dataclasses.replace(
            entry,
            metrics={
                **entry.metrics,
                "step_floor_us": specs.ProvenanceMetric(
                    value=entry.metrics["step_floor_us"]["value"],
                    unit=entry.metrics["step_floor_us"]["unit"],
                    tag=entry.metrics["step_floor_us"]["tag"],
                    source="reworded pipeline floor without legacy token",
                    band=entry.metrics["step_floor_us"]["band"],
                ),
            },
        )
        for entry in pp_sweep.regimes
    )
    reworded_sweep = dataclasses.replace(pp_sweep, regimes=reworded_entries)
    table = advisor.format_regime_table(reworded_sweep)
    assert "1-Stage Peak Floor Band" in table
    assert "E2E Pipeline Floor" in table
    assert "PP>1 rows list 1-stage floor" in table


def test_glm52_prefill_preset_uses_tp16_ep16() -> None:
    """Verify glm-5.2 prefill preset uses TP16 x EP16 and records labels."""
    sweep = advisor.advise_regimes(
        advisor.resolve_model_profile("glm-5.2"),
        advisor.resolve_chip_spec("tpu7x"),
        options=advisor.RegimeSweepOptions(),
    )
    prefill = next(
        entry for entry in sweep.regimes if entry.label.startswith("Long Prefill")
    )
    assert prefill.layout == "TP16 x EP16"
    assert sweep.submodule_labels["prefill"] == "Attn: TP16 · MoE: EP16"
    assert prefill.step_bound_us > 0.0


def test_cli_moe_mode_choices_and_dense_mlp_on_moe_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI --moe-mode covers all four choices and rejects dense_mlp on MoE."""
    for mode, expected_scope in (
        ("grouped_on_chip", "whole_step"),
        ("masked_on_chip", "whole_step"),
        ("grouped_in_hbm", "single_layer"),
    ):
        assert (
            advisor.main(
                [
                    "--model",
                    "qwen3.5-397b",
                    "--batch",
                    "16",
                    "--tp",
                    "8",
                    "--ep",
                    "8",
                    "--moe-mode",
                    mode,
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert f"Recommended: {expected_scope}" in out
    with pytest.raises(MegakernelConfigError, match="dense_mlp"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--batch",
                "16",
                "--tp",
                "8",
                "--ep",
                "8",
                "--moe-mode",
                "dense_mlp",
            ]
        )


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "qwen3.5-397b", "--dcp", "4", "--kv-split", "8"],
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--isl",
            "1024",
            "--context",
            "512",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--search-layer-groups",
            "--hbm-utilization-cap",
            "0.8",
        ],
        ["--model", "qwen3.5-397b", "--search-layer-groups", "--segment-layers", "2"],
        ["--model", "qwen3.5-397b", "--search-layer-groups", "--microbatches", "2"],
        ["--model", "qwen3.5-397b", "--search-layer-groups", "--spec-tokens", "2"],
        ["--model", "qwen3.5-397b", "--phase", "decode", "--microbatches", "2"],
        ["--model", "qwen3.5-397b", "--phase", "decode", "--chunk-size", "256"],
        ["--model", "qwen3.5-397b", "--phase", "decode", "--prefix-hit-rate", "0.5"],
        ["--model", "qwen3.5-397b", "--phase", "decode", "--spec-tokens", "2"],
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--chunk-size",
            "256",
            "--microbatches",
            "2",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--max-rows-per-call",
            "16",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--moe-mode",
            "masked_on_chip",
        ],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--layer-groups", "8"],
    ],
)
def test_cli_mode_and_phase_flag_rejections(argv: list[str]) -> None:
    """Verify incompatible CLI flag combinations fail closed."""
    with pytest.raises(MegakernelConfigError):
        advisor.main(argv)


def test_cli_json_rejects_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CLI JSON output fails closed on non-finite NaN values."""
    real_advise = cli.advise

    def _nan_report(*args: object, **kwargs: object) -> object:
        """Return a real AdvisorReport carrying a NaN scalar for CLI JSON test."""
        return dataclasses.replace(
            real_advise(*args, **kwargs),
            step_arithmetic_intensity=float("nan"),
        )

    monkeypatch.setattr(cli, "advise", _nan_report)
    with pytest.raises(ValueError, match="not JSON compliant"):
        advisor.main(["--model", "qwen3.5-397b", "--json"])


def test_advise_regimes_preserves_explicit_moe_mode_vmem() -> None:
    """Verify advise_regimes preserves explicit base_workload.moe_mode in VMEM."""
    profile = advisor.resolve_model_profile("kimi-k3")
    masked = advisor.advise_regimes(
        profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(
                moe_mode="masked_on_chip", moe_mode_explicit=True
            )
        ),
    )
    grouped = advisor.advise_regimes(
        profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(
                moe_mode="grouped_on_chip", moe_mode_explicit=True
            )
        ),
    )
    assert (
        masked.vmem_breakdown_bytes["moe_scratch_bytes"]
        != grouped.vmem_breakdown_bytes["moe_scratch_bytes"]
    )
    assert masked.per_token_vmem_bytes != grouped.per_token_vmem_bytes


def test_prefill_recommend_parallelism_uses_batch1_and_inherits_base_fields() -> None:
    """Verify prefill recommend_parallelism skips invalid DCP and keeps base fields."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    base = specs.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=4096,
        osl=512,
        moe_mode="masked_on_chip",
        moe_mode_explicit=True,
        efficiency=specs.EfficiencySpec(eta_hbm=0.77),
    )
    rec = advisor.recommend_parallelism(
        profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(phase="prefill", base_workload=base),
    )
    assert rec.dp == 1
    assert rec.tp >= 1
    decode_dcp = advisor.recommend_parallelism(
        profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(
            phase="decode",
            dcp=16,
            base_workload=dataclasses.replace(base, phase="decode"),
        ),
    )
    assert decode_dcp.tp * decode_dcp.pcp >= decode_dcp.dcp


def test_advise_regimes_rejects_empty_and_falsy_measurements() -> None:
    """Verify `advise_regimes` rejects empty dict or blank string measurements."""
    for falsy_measurements in ({}, ""):
        with pytest.raises(MegakernelConfigError):
            advisor.advise_regimes(
                "qwen3.5-397b", "tpu7x", measurements=falsy_measurements
            )


def test_advise_regimes_isolates_host_head_by_phase_and_workload_by_batch() -> None:
    """Verify sweeps keep hardware priors globally while isolating phase/workload."""
    batch_16 = 16
    tp_8 = 8
    step_time_b16 = 5000.0
    host_head_decode = 123.0
    decode_cal = {
        "schema": constants.MEASUREMENTS_SCHEMA,
        "source": {
            "kind": "xplane",
            "file": "decode_b16.xplane.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
            "batch": batch_16,
            "tp": tp_8,
            "dcp": 4,
        },
        "launch_gap_us": {"p50": 1.25, "p90": 1.5, "n": 10},
        "host_head_us": {"p50": host_head_decode, "p90": 200.0, "n": 4},
        "step_time_us": {"p50": step_time_b16, "p90": 5100.0, "n": 4},
        "step_coverage": {"fused_eligible_fraction": 0.9, "basis": "trace", "n": 4},
    }
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x", measurements=decode_cal)
    decode_small = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Small")
    )
    decode_med = find_regime_by_label_prefix(sweep)
    verify_small = next(
        entry for entry in sweep.regimes if entry.label.startswith("Spec Verify Small")
    )
    chunked_prefill = next(
        entry for entry in sweep.regimes if entry.label.startswith("Chunked Prefill")
    )

    assert decode_med.metrics["per_op_step_us"]["tag"] == "MEASURED"
    assert decode_med.metrics["per_op_step_us"]["value"] == pytest.approx(step_time_b16)
    assert decode_med.metrics["calibrated_host_head_us"]["tag"] == "MEASURED"
    assert decode_med.metrics["calibrated_host_head_us"]["value"] == pytest.approx(
        host_head_decode
    )
    assert decode_med.metrics["launch_gap_us"]["tag"] == "MEASURED"

    assert decode_small.metrics["per_op_step_us"]["tag"] == "ASSUMED"
    assert decode_small.metrics["step_coverage"]["tag"] == "ASSUMED"
    assert "calibrated_host_head_us" not in decode_small.metrics
    assert decode_small.metrics["host_head_us"]["tag"] == "ASSUMED"
    assert decode_small.metrics["launch_gap_us"]["tag"] == "MEASURED"
    assert any(
        flag.startswith("workload_measurements_dropped(") for flag in decode_small.flags
    )

    for other_phase in (verify_small, chunked_prefill):
        assert other_phase.metrics["per_op_step_us"]["tag"] == "ASSUMED"
        assert other_phase.metrics["step_coverage"]["tag"] == "ASSUMED"
        assert "calibrated_host_head_us" not in other_phase.metrics
        assert other_phase.metrics["host_head_us"]["tag"] == "ASSUMED"
        assert other_phase.metrics["launch_gap_us"]["tag"] == "MEASURED"


def test_advise_regimes_and_recommend_accept_other_phase_measurements() -> None:
    """Verify prefill measurements never break decode layout search on custom models."""
    base_profile = advisor.resolve_model_profile("qwen3.5-397b")
    custom_profile = dataclasses.replace(base_profile, name="custom-nonpreset-profile")
    prefill_meas = {
        "schema": "advisor.measurements.v1",
        "source": {"chip": "tpu7x", "model": custom_profile.name, "phase": "prefill"},
        "step_time_us": {"p50": 50000.0, "p90": 52000.0, "n": 4},
    }
    sweep_base = advisor.advise_regimes(custom_profile, "tpu7x")
    sweep_meas = advisor.advise_regimes(
        custom_profile,
        "tpu7x",
        options=advisor.RegimeSweepOptions(measurements=prefill_meas),
    )
    assert sweep_meas.parallelism == sweep_base.parallelism
    rec = advisor.recommend_parallelism(
        custom_profile,
        "tpu7x",
        options=advisor.ParallelismSearchOptions(
            phase="decode", measurements=prefill_meas
        ),
    )
    assert rec.tp >= 1


def test_compare_parallelism_candidates_scopes_measurements_per_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify candidate rows keep per_op_step_us when matching row dims != template."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    per_op_us = 12345.0
    cal = {
        "schema": "advisor.measurements.v1",
        "source": {
            "chip": "tpu7x",
            "model": profile.name,
            "phase": "decode",
            "tp": 8,
            "ep": 8,
            "dp": 2,
            "batch": 32,
        },
        "per_op_step_us": {"p50": per_op_us, "p90": per_op_us, "n": 5},
    }
    seen_per_op: dict[tuple[int, int, int, int], tuple[float, str]] = {}
    real_advise = verdict.advise

    def _recording_advise(
        prof: models.ModelProfile | str | Mapping[str, object],
        wl: advisor.WorkloadSpec,
        chip: advisor.ChipSpec | str = "tpu7x",
        measurements: object = None,
        *,
        priors: specs.CostModelPriors = specs.DEFAULT_COST_MODEL_PRIORS,
    ) -> specs.AdvisorReport:
        """Record per_op_step_us measurement provenance for each advised layout."""
        rep = real_advise(
            prof,
            wl,
            chip,
            measurements=cast("specs.MeasurementsData | None", measurements),
            priors=priors,
        )
        metric = rep.metrics["per_op_step_us"]
        key = (wl.tp, wl.ep, wl.dp, wl.batch)
        seen_per_op[key] = (float(metric["value"]), str(metric["tag"]))
        return rep

    monkeypatch.setattr(verdict, "advise", _recording_advise)
    template = advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=4, ep=4)
    layouts = [
        advisor.ParallelLayout(tp=4, ep=4, dp=1),
        advisor.ParallelLayout(tp=8, ep=8, dp=2),
    ]
    advisor.compare_parallelism_candidates(
        profile, layouts, chip="tpu7x", base_workload=template, measurements=cal
    )
    assert seen_per_op[(4, 4, 1, 16)][1] != "MEASURED"
    assert seen_per_op[(8, 8, 2, 32)] == (pytest.approx(per_op_us), "MEASURED")


def test_dp8_sweep_deduplicates_duplicate_small_decode_regimes() -> None:
    """Deduplicate identical post-snap regimes on dp=8 while keeping dp<8 at 12 rows."""
    k, n_def = constants.DEFAULT_SPEC_TOKENS, EXPECTED_DEFAULT_REGIMES
    assert (
        len(_build_reference_workloads(specs.WorkloadSpec(dp=4, tp=4, ep=16), k))
        == n_def
    )
    dp8 = _build_reference_workloads(specs.WorkloadSpec(dp=8, tp=2, ep=16), k)
    assert len(dp8) == n_def - 2
    assert [
        (lbl, w.batch)
        for lbl, w in dp8
        if lbl.startswith(("Decode Small", "Decode Low"))
    ] == [("Decode Small (B=8, T=1, 4K)", 8)]
    assert [
        (lbl, w.batch)
        for lbl, w in dp8
        if lbl.startswith(("Spec Verify Small", "Spec Verify Low"))
    ] == [(f"Spec Verify Small (B=8, K={k})", 8)]

    sw = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            layout=models.ParallelLayout(tp=4, dp=8, ep=32)
        ),
    )
    assert [
        e.label
        for e in sw.regimes
        if e.label.startswith(("Decode Small", "Decode Low"))
    ] == ["Decode Small (B=8, T=1, 4K)"]
    ver = [
        e.label
        for e in sw.regimes
        if e.label.startswith(("Spec Verify Small", "Spec Verify Low"))
    ]
    assert len(ver) == 1
    assert ver[0].startswith("Spec Verify Small (B=8, K=")


def test_cli_kv_dtype_and_kv_page_size_flags_and_calibrate_rejection(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify `--kv-dtype` and `--kv-page-size` CLI options and calibrate rejection."""
    base = [
        "--model",
        "qwen3.5-397b",
        "--chip",
        "tpu7x",
        "--tp",
        "8",
        "--ep",
        "8",
        "--kv-dtype",
        "turboquant_4bit_nc",
    ]
    ctx = ["--batch", "64", "--context", "131072"]
    assert cli.main([*base, *ctx, "--kv-page-size", "16", "--json", "-"]) == 0
    p16 = json.loads(capsys.readouterr().out)
    assert "kv_or_state_dtype_not_in_core" in p16["core_blockers"]
    assert cli.main([*base, *ctx, "--kv-page-size", "64", "--json", "-"]) == 0
    assert p16["hbm_used_gb"] > json.loads(capsys.readouterr().out)["hbm_used_gb"]
    assert cli.main([*base, "--kv-page-size", "16", "--regime-sweep"]) == 0
    assert "kv=turboquant_4bit_nc" in capsys.readouterr().out

    tr = tmp_path / "trace.json"
    tr.write_text("{}", encoding="utf-8")
    cal_cmd = [
        "calibrate",
        "--trace",
        str(tr),
        "--out",
        str(tmp_path / "m.json"),
        "--kv-page-size",
        "16",
    ]
    with pytest.raises(SystemExit):
        cli.main(cal_cmd)
    assert "--kv-page-size" in capsys.readouterr().err


def test_recommend_parallelism_rejects_non_hbm_with_mesh_reason() -> None:
    """Verify non-HBM mesh rejections report topology/sharding causes, not HBM OOM."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    opts_t = advisor.ParallelismSearchOptions
    for opts in (opts_t(dp=3), opts_t(tp=3)):
        with pytest.raises(MegakernelConfigError) as exc:
            advisor.recommend_parallelism(q35, "tpu7x", options=opts)
        err = str(exc.value)
        assert "fits in HBM" not in err
        assert "slice_topology_unsupported" in err


def test_oom_regime_entry_zero_splits_preserves_infeasible_scope_bound() -> None:
    """Verify OOM regime entries report 0 splits while scopes keep infeasible bounds."""
    q35, chip = (
        advisor.resolve_model_profile("qwen3.5-397b"),
        resolve_chip_spec("tpu7x"),
    )
    low_wl = specs.WorkloadSpec(
        phase="decode",
        batch=1,
        batch_explicit=True,
        tp=8,
        ep=8,
        context=4096,
        vmem_budget_mib=4.0,
    )
    cand = regimes.score_parallelism_candidate(q35, chip, low_wl)
    assert not cand.invalid_reasons
    assert cand.recommendation is not None
    assert cand.meets_pref is False
    low_ws = next(
        s for s in advisor.advise(q35, low_wl, chip).scopes if s.scope == "whole_step"
    )
    assert not low_ws.feasible
    assert low_ws.max_vmem_tokens == 0
    assert low_ws.num_vmem_splits >= 1
    assert low_ws.step_bound_us > 0.0

    oom_e = [e for e in advisor.advise_regimes(q35, "v6e").regimes if not e.hbm_fits]
    assert oom_e
    assert all(e.num_vmem_splits == 0 for e in oom_e)
    first = oom_e[0]
    rep = advisor.advise(q35, specs.workload_spec_from_mapping(first.workload), "v6e")
    sc = next(s for s in rep.scopes if s.scope == rep.recommended_scope)
    assert sc.num_vmem_splits >= 1
    assert sc.step_bound_us == pytest.approx(first.step_bound_us, abs=0.1)


def _assert_cli_fail_closed_flags_and_sweep_stderr(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify CLI fail-closed flags, kv-split auto-dcp sync, and preset stderr."""
    q35 = ["--model", "qwen3.5-397b", "--chip", "tpu7x"]
    glm = ["--model", "glm-5.2", "--chip", "tpu7x"]
    bad_args = (
        [*q35, "--kv-page-size", "32"],
        [*q35, "--kv-dtype", "turboquant_4bit_nc", "--kv-page-size", "32"],
        [*q35, "--kv-dtype", "fp8", "--kv-page-size", "64"],
        [*q35, "--phase", "prefill", "--dcp", "2"],
        [*q35, "--phase", "mixed", "--max-rows-per-call", "16"],
        [*glm, "--state-dtype", "bf16"],
        [*glm, "--dcp", "4", "--kv-split", "8"],
        [*q35, "--search-layer-groups", "--phase", "prefill", "--spec-tokens", "2"],
    )
    for argv in bad_args:
        with pytest.raises(MegakernelConfigError):
            advisor.main(argv)
    assert advisor.main([*glm, "--kv-split", "2"]) == 0
    capsys.readouterr()
    assert advisor.main([*q35, "--regime-sweep", "--tp", "8", "--ep", "8"]) == 0
    assert "preset" not in capsys.readouterr().err.lower()

    cfg_path = tmp_path / "qwen_cfg.json"
    cfg_path.write_text(
        json.dumps(load_hf_snapshot_config("qwen3.5-397b")), encoding="utf-8"
    )
    assert (
        advisor.main(["--config", str(cfg_path), "--regime-sweep", "--json", "-"]) == 0
    )
    assert "Config matched validated preset qwen3.5-397b" in capsys.readouterr().err


def test_regime_sweep_tailoring_warnings_and_cli_fail_closed_flags(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify OOM tailoring guide, eval_moe_mode parity, CLI guards, and warnings."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    oom_g = advisor.advise_regimes(
        q35,
        "v6e",
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(tp=1, ep=1)
        ),
    ).tailoring_guide
    assert oom_g
    assert all(t in oom_g[0] for t in ("WARNING:", "HBM", "T <", "T >="))

    rep = advisor.advise(
        q35, specs.WorkloadSpec(phase="decode", tp=8, ep=8, batch=16), "tpu7x"
    )
    assert "eval_moe_mode" not in rep.to_dict()
    txt = text_format.format_advisor_summary(
        dataclasses.replace(rep, flags=("unquantized_default_dtype",))
    )
    assert (
        "WARNING: Config has no quantization_config block; using default dtype." in txt
    )
    _assert_cli_fail_closed_flags_and_sweep_stderr(capsys, tmp_path)


def test_regime_effective_moe_mode_vmem_and_kv_page_size_forwarding() -> None:
    """Verify effective MoE mode for VMEM and kv_page_size layout forwarding."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    wl_moe = specs.WorkloadSpec(
        phase="decode",
        tp=16,
        dp=16,
        ep=256,
        moe_mode="grouped_on_chip",
        moe_mode_explicit=True,
    )
    sw = advisor.advise_regimes(
        q35,
        "tpu7x",
        options=advisor.RegimeSweepOptions(base_workload=wl_moe, tp=16, dp=16, ep=256),
    )
    mv = vmem.compute_per_token_vmem_bytes(
        q35, wl_moe, moe_mode_override="masked_on_chip"
    )
    assert sw.per_token_vmem_bytes == mv["total_per_token_bytes"]
    assert sw.vmem_breakdown_bytes["moe_scratch_bytes"] == mv["moe_scratch_bytes"]

    q35_tq, chip = (
        dataclasses.replace(q35, kv_dtype="turboquant_4bit_nc"),
        resolve_chip_spec("tpu7x"),
    )
    bp = specs.WorkloadSpec(batch=16, context=65536, kv_page_size=128)
    opts_t = advisor.ParallelismSearchOptions
    for extra in ({}, {"tp": 8, "ep": 8}):
        sel = _select_layouts_for_target(
            _EvalTarget(q35_tq, chip), bp, opts_t(**extra, kv_page_size=64)
        )
        assert sel.decode.hbm_used_gb > 0.0
    with pytest.raises(MegakernelConfigError, match="kv_page_size"):
        _select_layouts_for_target(
            _EvalTarget(q35_tq, chip),
            specs.WorkloadSpec(batch=16, context=65536, kv_page_size=64),
            opts_t(kv_page_size=128),
        )


def test_recommend_parallelism_optimal_dcp_and_fusion_break_pref() -> None:
    """Verify optimal DCP wins at equal cores and meets_pref falls back cleanly."""
    chip, opts_t = resolve_chip_spec("tpu7x"), advisor.ParallelismSearchOptions
    for slug in ("qwen3.5-397b", "kimi-k3"):
        prof = advisor.resolve_model_profile(slug)
        for obj in ("step", "throughput"):
            wl = specs.WorkloadSpec(
                phase="decode", batch=16, context=32768, objective=obj
            )
            rec = advisor.recommend_parallelism(
                prof, chip, options=opts_t(base_workload=wl)
            )
            assert rec.dcp > 1
            opt_r = advisor.advise(prof, wl.with_layout(rec), chip)
            d1_r = advisor.advise(
                prof, dataclasses.replace(wl.with_layout(rec), dcp=1), chip
            )
            key = "step_floor_us" if obj == "step" else "throughput_tok_s_per_chip"
            ov, dv = (
                float(opt_r.metrics[key]["value"]),
                float(d1_r.metrics[key]["value"]),
            )
            assert ov < dv if obj == "step" else ov > dv

    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    lg_wl = specs.WorkloadSpec(
        phase="decode", batch=16, context=32768, tp=8, ep=8, segment_layers=4
    )
    assert regimes.score_parallelism_candidate(qwen, chip, lg_wl).meets_pref is True


def test_recommend_parallelism_explicit_dcp_syncs_kv_split() -> None:
    """Verify explicit dcp in ParallelismSearchOptions syncs stale kv_split."""
    bwl = specs.WorkloadSpec(phase="decode", batch=16, context=32768, kv_split=2)
    dcp_target = 4
    rec = advisor.recommend_parallelism(
        advisor.resolve_model_profile("qwen3.5-397b"),
        resolve_chip_spec("tpu7x"),
        options=advisor.ParallelismSearchOptions(dcp=dcp_target, base_workload=bwl),
    )
    assert (rec.dcp, bwl.with_layout(rec).dcp) == (dcp_target, dcp_target)


def test_regime_search_measurements_dedup_and_tailoring_gaps(tmp_path: Path) -> None:
    """Verify regime candidate None, prefill kv_split, path meas, dedup, and rule2."""
    qwen, chip = (
        advisor.resolve_model_profile("qwen3.5-397b"),
        resolve_chip_spec("tpu7x"),
    )
    bad_score = regimes.score_parallelism_candidate(
        qwen, chip, specs.WorkloadSpec(tp=3, ep=1)
    )
    assert bad_score.invalid_reasons
    assert bad_score.recommendation is None

    pf_wl, exp_kv_split = specs.WorkloadSpec(phase="prefill", kv_split=2), 2
    pf_s = advisor.ParallelismSearchOptions(phase="prefill", base_workload=pf_wl)
    cand_wl = regimes.build_candidate_workload(pf_wl, pf_s, (8, 8, 1, 8), 0)
    assert cand_wl.kv_split == exp_kv_split
    assert advisor.recommend_parallelism(qwen, chip, options=pf_s).tp >= 1

    mp = tmp_path / "meas.json"
    mp.write_text(
        json.dumps(
            {
                "schema": specs.MEASUREMENTS_SCHEMA,
                "source": {
                    "desc": "path-meas",
                    "kind": "xprof_trace",
                    "chip": "tpu7x",
                    "model": "qwen3.5-397b",
                    "phase": "decode",
                },
                "launch_gap_us": {"p50": 1.0, "p90": 1.2},
            }
        ),
        encoding="utf-8",
    )
    sw_m = advisor.advise_regimes(
        "qwen3.5-397b", "tpu7x", options=advisor.RegimeSweepOptions(measurements=mp)
    )
    assert "meas.json" in sw_m.measurements_source

    pq = models.DEPLOYMENT_PRESETS["qwen3.5-397b"]
    wd = specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8)
    assert len(
        _with_preset_prefill_tagged((("Decode A", wd), ("Decode B", wd)), pq)
    ) == 1 + len(pq.prefill_windows)

    for exp, ws_b, s_b, lg_f in (
        ("scope='single_layer' or 'layer_group'", 8, 16, (True, True)),
        ("for both whole_step and single_layer", 16, 16, (False, True)),
        ("single_layer max_vmem_tokens=8", 16, 8, (False, False)),
    ):
        assert exp in regimes.build_rule_two_guide(
            "whole_step", ws_b, 64, s_b, layer_group_flags=lg_f
        )

    mfb = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(
                moe_mode="grouped_in_hbm", moe_mode_explicit=False
            )
        ),
    )
    assert mfb.vmem_breakdown_bytes["moe_scratch_bytes"] > 0


def test_search_policy_all_eight_knobs_and_cli_kv_split_preservation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify all 8 SearchPolicy fields affect search, bool rejection, and kv_split."""
    t7 = resolve_chip_spec("tpu7x")
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    pol_cls = specs.SearchPolicy

    base_rec = advisor.recommend_parallelism(q35, t7)
    tp_rec = advisor.recommend_parallelism(
        q35,
        t7,
        options=advisor.ParallelismSearchOptions(policy=pol_cls(tp_candidates=(16,))),
    )
    assert (base_rec.tp, tp_rec.tp) == (8, 16)

    dcp_wl = specs.WorkloadSpec(phase="decode", batch=16, context=32768, isl=32768)
    dcp_def = advisor.recommend_parallelism(
        q35, t7, options=advisor.ParallelismSearchOptions(base_workload=dcp_wl)
    )
    dcp_cap = advisor.recommend_parallelism(
        q35,
        t7,
        options=advisor.ParallelismSearchOptions(
            base_workload=dcp_wl, policy=pol_cls(max_dcp_power_bits=1)
        ),
    )
    assert dcp_def.dcp > 1
    assert dcp_cap.dcp == 1

    hb_rec = advisor.recommend_parallelism(
        q35,
        t7,
        options=advisor.ParallelismSearchOptions(
            policy=pol_cls(recommend_high_batch=4096)
        ),
    )
    hc_rec = advisor.recommend_parallelism(
        q35,
        t7,
        options=advisor.ParallelismSearchOptions(
            policy=pol_cls(recommend_high_ctx=524288)
        ),
    )
    assert hb_rec.tp > base_rec.tp
    assert hc_rec.tp > base_rec.tp

    sat_cap = 256
    sw_def = advisor.advise_regimes(q35, t7)
    sw_sat_base = advisor.advise_regimes(
        q35,
        t7,
        options=advisor.RegimeSweepOptions(policy=pol_cls(saturation_base_batch=64)),
    )
    sw_sat_cap = advisor.advise_regimes(
        q35,
        t7,
        options=advisor.RegimeSweepOptions(
            policy=pol_cls(saturation_batch_cap=sat_cap)
        ),
    )
    def_sat_b = find_regime_by_label_prefix(sw_def, "Decode Saturated").workload[
        "batch"
    ]
    assert (
        find_regime_by_label_prefix(sw_sat_base, "Decode Saturated").workload["batch"]
        != def_sat_b
    )
    assert (
        find_regime_by_label_prefix(sw_sat_cap, "Decode Saturated").workload["batch"]
        == sat_cap
    )

    lg_wl = specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8)
    lg_def = verdict.search_layer_groups(q35, lg_wl, t7)
    lg_sub = verdict.search_layer_groups(
        q35, lg_wl, t7, policy=pol_cls(equal_split_group_counts=(1, 2))
    )
    assert len(lg_sub.candidates) < len(lg_def.candidates)

    seg_wl = specs.WorkloadSpec(
        phase="decode", batch=16, context=32768, tp=8, ep=8, segment_layers=4
    )
    assert (
        regimes.score_parallelism_candidate(
            q35,
            t7,
            seg_wl,
            opts=_SearchEvalOpts(policy=pol_cls(allow_layer_group_fallback=False)),
        ).meets_pref
        is False
    )

    for axis in ("dp", "pp", "dcp", "pcp", "ep", "tp", "kv_page_size"):
        with pytest.raises(MegakernelConfigError):
            advisor.ParallelismSearchOptions(**cast("dict[str, Any]", {axis: True}))

    capsys.readouterr()
    rc = cli.main(
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "decode",
            "--batch",
            "16",
            "--context",
            "32768",
            "--kv-split",
            "2",
            "--json",
            "-",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "DCP2" in payload["layout"]
    assert "DCP4" not in payload["layout"]
    with pytest.raises(MegakernelConfigError):
        advisor.recommend_parallelism(
            q35,
            t7,
            options=advisor.ParallelismSearchOptions(
                tp=2, base_workload=specs.WorkloadSpec(phase="decode", kv_split=4)
            ),
        )


def test_cli_aligns_default_batch_to_dp_rejects_decode_pcp_and_zero_floor_ovh(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify DP batch alignment, decode/verify PCP guard, zero_floor, and sweep PCP."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    t7 = resolve_chip_spec("tpu7x")

    # Omitting batch aligns default batch (1 on prefill, 16 on decode) to dp.
    prefill_rec = advisor.recommend_parallelism(
        qwen, t7, options=advisor.ParallelismSearchOptions(phase="prefill", dp=2)
    )
    expected_dp2 = 2
    assert prefill_rec.dp == expected_dp2
    rc_prefill = cli.main(
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--tp",
            "1",
            "--dp",
            "8",
            "--ep",
            "8",
            "--json",
            "-",
        ]
    )
    assert rc_prefill == 0
    prefill_payload = json.loads(capsys.readouterr().out)
    assert prefill_payload["active_tokens"] == constants.DEFAULT_PREFILL_ISL

    rc_decode = cli.main(
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "decode",
            "--tp",
            "1",
            "--dp",
            "32",
            "--json",
            "-",
        ]
    )
    assert rc_decode == 0
    decode_payload = json.loads(capsys.readouterr().out)
    assert decode_payload["active_tokens"] == 1

    # Explicit batch that is not divisible by dp must still fail.
    with pytest.raises(MegakernelConfigError, match="batch"):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--phase",
                "prefill",
                "--tp",
                "1",
                "--dp",
                "8",
                "--ep",
                "8",
                "--batch",
                "1",
            ]
        )

    # CLI rejects --pcp > 1 on decode and verify while keeping sweep --pcp 2 valid.
    for phase_args in (["--phase", "decode"], ["--phase", "verify"], []):
        with pytest.raises(MegakernelConfigError, match="--pcp > 1"):
            cli.main(
                [
                    "--model",
                    "qwen3.5-397b",
                    *phase_args,
                    "--tp",
                    "8",
                    "--ep",
                    "8",
                    "--pcp",
                    "2",
                ]
            )

    assert cli.main(["--model", "qwen3.5-397b", "--regime-sweep", "--pcp", "2"]) == 0
    sweep_txt = capsys.readouterr().out
    assert "Decode Parallelism: TP8 x EP8 [" in sweep_txt
    assert "Decode Parallelism: TP8 x EP8 x PCP2" not in sweep_txt
    assert "decode Attn: TP8 \u00b7" in sweep_txt
    assert "Prefill Parallelism: TP8 x EP8 x PCP2 [2x2x2" in sweep_txt

    # zero_floor rejects positive op_overhead_us in both API and CLI.
    with pytest.raises(MegakernelConfigError, match="zero_floor"):
        advisor.advise(
            qwen,
            specs.WorkloadSpec(
                phase="decode",
                batch=16,
                tp=8,
                ep=8,
                dispatch_regime="zero_floor",
                op_overhead_us=50.0,
            ),
            t7,
        )
    with pytest.raises(MegakernelConfigError, match="zero_floor"):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--ep",
                "8",
                "--dispatch-regime",
                "zero_floor",
                "--op-overhead-us",
                "50",
            ]
        )

    # Explicit op_overhead_us overrides calibrated trace launch_gap_us.
    cal_meas = specs.MeasurementsData(
        source_desc="xplane:cal.pb",
        source_kind="xplane",
        launch_gap_p50_us=1.0,
        launch_gap_p90_us=1.5,
        launch_gap_n=12,
    )
    explicit_gap_us = 5.0
    rep_ovh = advisor.advise(
        qwen,
        specs.WorkloadSpec(
            phase="decode",
            batch=16,
            tp=8,
            ep=8,
            op_overhead_us=explicit_gap_us,
        ),
        t7,
        measurements=cal_meas,
    )
    per_op_ovh = next(s for s in rep_ovh.scopes if s.scope == "per_op")
    assert per_op_ovh.launch_us == pytest.approx(
        per_op_ovh.ops_per_step * explicit_gap_us
    )
    assert rep_ovh.metrics["launch_gap_us"]["value"] == pytest.approx(explicit_gap_us)


def test_sweep_objective_both_preserves_split_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify candidate scoring skips layout compare while sweeps keep split flags."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    t7 = resolve_chip_spec("tpu7x")

    step_score = regimes.score_parallelism_candidate(
        qwen,
        t7,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, objective="step"),
    )

    def _fail_compare(*_args: object, **_kwargs: object) -> dict[str, object]:
        """Fail if layout comparison runs inside score_parallelism_candidate."""
        pytest.fail("score_parallelism_candidate should score with objective='step'")

    monkeypatch.setattr(verdict, "compare_parallelism_candidates", _fail_compare)
    both_score = regimes.score_parallelism_candidate(
        qwen,
        t7,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, objective="both"),
    )
    assert both_score == step_score
    monkeypatch.undo()

    split_sweep = advisor.advise_regimes(
        qwen,
        t7,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(objective="both"),
            tp=8,
            ep=8,
            dcp=4,
        ),
    )
    assert any("objective_split" in entry.flags for entry in split_sweep.regimes)

    unequal_sweep = advisor.advise_regimes(
        qwen,
        t7,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(objective="both"),
            tp=16,
            ep=16,
        ),
    )
    assert any(
        "layout_not_comparable" in entry.flags for entry in unequal_sweep.regimes
    )


def test_mixed_regime_preserves_explicit_spec_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Mixed Decode+Prefill keeps explicit spec_tokens across sweeps."""
    explicit_spec = 5
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(spec_tokens=explicit_spec)
        ),
    )
    mixed_entry = next(e for e in sweep.regimes if e.phase == "mixed")
    assert mixed_entry.workload["spec_tokens"] == explicit_spec
    for entry in sweep.regimes:
        if entry.phase in ("decode", "prefill"):
            assert entry.workload["spec_tokens"] == 0

    default_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    default_mixed = next(e for e in default_sweep.regimes if e.phase == "mixed")
    assert default_mixed.workload["spec_tokens"] == 0

    batch = 16
    cli_mixed = _main_json(
        capsys,
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "mixed",
            "--batch",
            str(batch),
            "--chunk-size",
            "256",
            "--spec-tokens",
            str(explicit_spec),
        ],
    )
    cli_zero = _main_json(
        capsys,
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "mixed",
            "--batch",
            str(batch),
            "--chunk-size",
            "256",
            "--spec-tokens",
            "0",
        ],
    )
    assert (
        int(cast("int", cli_mixed["active_tokens"]))
        - int(cast("int", cli_zero["active_tokens"]))
        == batch * explicit_spec
    )
    rec = advisor.recommend_parallelism(
        advisor.resolve_model_profile("qwen3.5-397b"),
        "tpu7x",
        options=advisor.ParallelismSearchOptions(
            phase="mixed", base_workload=specs.WorkloadSpec(spec_tokens=explicit_spec)
        ),
    )
    assert rec.spec_tokens == explicit_spec


def test_recommend_parallelism_kimi_k3_selects_dcp32_and_fits_decode_saturated() -> (
    None
):
    """Verify auto TP/DCP search selects DCP32 for kimi-k3 so Decode Saturated fits."""
    prof = advisor.resolve_model_profile("kimi-k3")
    rec = advisor.recommend_parallelism(prof, "tpu7x")
    expected_mesh = (32, 32, 32)
    assert (rec.tp, rec.ep, rec.dcp) == expected_mesh
    sw = advisor.advise_regimes(
        prof,
        "tpu7x",
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    sat = next(e for e in sw.regimes if "Decode Saturated" in e.label)
    sat_wl = sat.workload
    assert (sat_wl["tp"], sat_wl["ep"], sat_wl["dcp"]) == expected_mesh
    assert sat.hbm_fits is True
