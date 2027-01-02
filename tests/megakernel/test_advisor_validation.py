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
"""Soundness envelope, verdict ranking, and empirical validation tests."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast, get_args

import pytest

from tests.megakernel.advisor_test_helpers import (
    ADVISOR_DATA_DIR,
    ROUND_HALF_UNIT_US,
    build_preset_workload,
    load_all_hf_snapshots,
    make_chip,
    make_profile,
    make_workload,
    minimal_valid_core_layout,
    scope_by_name,
)
from tests.megakernel.test_advisor_bounds import (
    case_chips,
    case_layouts,
    case_workload,
    iter_case_grid,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    cli,
    constants,
    models,
    roofline,
    specs,
    text_format,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.__main__ import _run_cli_entrypoint
from vllm_torchtpu.megakernel.advisor.cli import _disallowed_flags_for_mode
from vllm_torchtpu.megakernel.advisor.regimes import (
    _EvalTarget,
    _select_layouts_for_target,
)
from vllm_torchtpu.megakernel.advisor.roofline import (
    EvaluatedScopes,
    ScopeEvalOptions,
    _ScopeContextBuilder,
    _split_residual,
    _StageEvalTarget,
    build_stage_plan,
    evaluate_pipeline_stage_totals,
    evaluate_scopes_for_context,
    evaluate_scopes_with_context,
    is_calibrated_trace,
)
from vllm_torchtpu.megakernel.advisor.specs import workload_dim_mismatches
from vllm_torchtpu.megakernel.advisor.verdict import _scope_sync_boundaries
from vllm_torchtpu.megakernel.advisor.vmem import select_adaptive_ring
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles

MEASURED_CORPUS_PATH = ADVISOR_DATA_DIR / "measured_points.json"
REQUIRED_MEASURED_KEYS = frozenset(
    {
        "id",
        "provenance_kind",
        "model",
        "chip",
        "scope",
        "workload",
        "layout",
        "step_time_us",
        "n",
    }
)
REQUIRED_PUBLIC_SOURCE_KEYS = frozenset(
    {"source_url", "source_quote", "approximate", "assumptions", "rows_quote"}
)
PHASES: dict[str, advisor.Phase] = {
    "decode": "decode",
    "prefill": "prefill",
    "verify": "verify",
    "mixed": "mixed",
}
MOE_MODES: dict[str, advisor.MoEMode] = {
    "masked_on_chip": "masked_on_chip",
    "grouped_on_chip": "grouped_on_chip",
    "grouped_in_hbm": "grouped_in_hbm",
}
VALID_BINDING_UNITS = frozenset(
    {"hbm", "pcie", "matmul", "vector", "comm", "launch", "host"}
)
VALID_SCOPE_ASSUMPTIONS = frozenset(
    {
        "launch_gap_us",
        "collective_latency_us",
        "prefill_attn_dot_dtype",
        "boundary_sync_hop_factor",
        "per_op_collective_call_factor",
    }
)
ALL_SCOPES = ("per_op", "single_layer", "layer_group", "whole_step")
COMPARISON_WORKLOAD = advisor.WorkloadSpec(
    phase="decode", batch=16, context=4096, objective="both"
)
ROUND_EPS_US = 1e-9
TWO_FIELD_ROUND_TOL_US = 2 * ROUND_HALF_UNIT_US + ROUND_EPS_US
THREE_FIELD_ROUND_TOL_US = 3 * ROUND_HALF_UNIT_US + ROUND_EPS_US
FOUR_FIELD_ROUND_TOL_US = 4 * ROUND_HALF_UNIT_US + ROUND_EPS_US
BAND_LEN = 2
LAYOUT_CHIP_COMPARISON_CASES: tuple[tuple[str, advisor.ParallelLayout, int], ...] = (
    ("tpu7x", advisor.ParallelLayout(tp=8, ep=8, dcp=4), 4),
    ("tpu7x", advisor.ParallelLayout(tp=2, ep=8, dp=4), 4),
    ("tpu7x", advisor.ParallelLayout(tp=8, ep=8, dp=2, dcp=4), 8),
    ("tpu7x", advisor.ParallelLayout(tp=16, ep=16), 8),
    ("tpu7x", advisor.ParallelLayout(tp=1, ep=32, dcp=32), 16),
    ("tpu7x", advisor.ParallelLayout(tp=1, ep=1, pp=8), 4),
    ("tpu7x", advisor.ParallelLayout(tp=8, ep=8, pcp=2), 4),
    ("v6e", advisor.ParallelLayout(tp=8, ep=8), 8),
)
INVALID_SHARDING_LAYOUTS: tuple[advisor.ParallelLayout, ...] = (
    advisor.ParallelLayout(tp=64, ep=64),
    advisor.ParallelLayout(tp=16, ep=16, pp=3),
    advisor.ParallelLayout(tp=4, ep=4),
)


@dataclasses.dataclass(frozen=True)
class _Qwen35OracleTotals:
    """Independent Qwen3.5 HBM byte and padded FLOP totals."""

    step_weights_bytes: float
    state_act_bytes: float
    dense_flops: float
    moe_padded_flops: float


def _build_workload_from_point(point: dict[str, object]) -> advisor.WorkloadSpec:
    """Construct a typed `WorkloadSpec` from a validation point dictionary."""
    workload_raw = point["workload"]
    if type(workload_raw) is not dict:
        msg = f"Expected dict workload, got {type(workload_raw).__name__}"
        raise TypeError(msg)
    defaults = advisor.WorkloadSpec()
    phase_str = str(workload_raw.get("phase", defaults.phase))
    if phase_str not in PHASES:
        msg = f"Unsupported phase: {phase_str!r}"
        raise ValueError(msg)
    moe_str = str(workload_raw.get("moe_mode", defaults.moe_mode))
    if moe_str not in MOE_MODES:
        msg = f"Unsupported moe_mode: {moe_str!r}"
        raise ValueError(msg)
    return advisor.WorkloadSpec(
        phase=PHASES[phase_str],
        batch=int(str(workload_raw.get("batch", defaults.batch))),
        isl=int(str(workload_raw.get("isl", defaults.isl))),
        osl=int(str(workload_raw.get("osl", defaults.osl))),
        context=int(str(workload_raw.get("context", defaults.context))),
        spec_tokens=int(str(workload_raw.get("spec_tokens", defaults.spec_tokens))),
        chunk_size=int(str(workload_raw.get("chunk_size", defaults.chunk_size))),
        tp=int(str(workload_raw.get("tp", defaults.tp))),
        pp=int(str(workload_raw.get("pp", defaults.pp))),
        dp=int(str(workload_raw.get("dp", defaults.dp))),
        ep=int(str(workload_raw.get("ep", defaults.ep))),
        dcp=int(str(workload_raw.get("dcp", defaults.dcp))),
        pcp=int(str(workload_raw.get("pcp", defaults.pcp))),
        moe_mode=MOE_MODES[moe_str],
    )


def _install_counting_eval(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Patch `verdict.evaluate_scopes_with_context` and return mutable call counter."""
    call_counts = [0]

    def _counting_eval(
        profile: models.ModelProfile,
        eval_workload: specs.WorkloadSpec,
        chip_spec: advisor.ChipSpec,
        *,
        options: ScopeEvalOptions | None = None,
    ) -> EvaluatedScopes:
        """Increment call count and delegate to `evaluate_scopes_with_context`."""
        call_counts[0] += 1
        return evaluate_scopes_with_context(
            profile, eval_workload, chip_spec, options=options
        )

    monkeypatch.setattr(verdict, "evaluate_scopes_with_context", _counting_eval)
    return call_counts


def _roofline_boundary_sync_fd_deltas(
    profile: advisor.ModelProfile,
    workload: advisor.WorkloadSpec,
    chip: advisor.ChipSpec,
) -> tuple[EvaluatedScopes, dict[advisor.FusionScope, float]]:
    """Return evaluated scopes and per-scope boundary-sync FD upper deltas."""
    evaluated = evaluate_scopes_with_context(profile, workload, chip)
    # Zero first_slot_bytes to isolate boundary-sync hop delta from DMA fill/drain.
    zero_slot_ctx = dataclasses.replace(evaluated.scope_context, first_slot_bytes=0.0)
    est_with_factor, _ = evaluate_scopes_for_context(
        zero_slot_ctx,
        profile,
        evaluated.eval_workload,
        upper_priors=(True, True),
    )
    est_without_factor, _ = evaluate_scopes_for_context(
        zero_slot_ctx,
        profile,
        evaluated.eval_workload,
        upper_priors=(False, True),
    )
    fill_deltas = {
        est_w.scope: est_w.step_upper_us - est_wo.step_upper_us
        for est_w, est_wo in zip(est_with_factor, est_without_factor, strict=True)
    }
    return evaluated, fill_deltas


def _assert_boundary_sync_sensitivity_matches_fd(
    label: str,
    profile: advisor.ModelProfile,
    workload: advisor.WorkloadSpec,
    chip: advisor.ChipSpec,
    report: advisor.AdvisorReport,
) -> tuple[EvaluatedScopes, dict[advisor.FusionScope, float]]:
    """Verify `boundary_sync_hop_factor` sensitivity matches roofline FD delta."""
    evaluated, fill_deltas = _roofline_boundary_sync_fd_deltas(profile, workload, chip)
    per_op_est = report.scopes[0]
    candidates = [
        est
        for est in report.scopes
        if est.scope == "per_op"
        or (
            est.feasible
            and est.step_bound_us <= per_op_est.step_bound_us
            and est.step_achievable_us <= per_op_est.step_achievable_us
        )
    ]
    fastest = next(est for est in candidates if est.scope == report.recommended_scope)
    upper_winner = min(
        candidates,
        key=lambda est: (est.step_upper_us, est.step_bound_us, est.ops_per_step),
    )
    if upper_winner.scope != fastest.scope:
        challenger = upper_winner
    else:
        others = [est for est in candidates if est.scope != fastest.scope]
        challenger = (
            min(others, key=lambda est: est.step_bound_us)
            if others
            else report.scopes[0]
        )
    expected_sync_delta = abs(
        fill_deltas[challenger.scope] - fill_deltas[fastest.scope]
    )
    by_name = {
        str(item["name"]): float(str(item["sensitivity_us"]))
        for item in report.unresolved_assumptions
    }
    assert "boundary_sync_hop_factor" in by_name, label
    assert (
        abs(by_name["boundary_sync_hop_factor"] - expected_sync_delta)
        <= FOUR_FIELD_ROUND_TOL_US
    ), f"{label}: {by_name['boundary_sync_hop_factor']} vs {expected_sync_delta}"
    return evaluated, fill_deltas


def _small_dense_profile() -> advisor.ModelProfile:
    """Build a small hybrid GQA+GDN+dense-MLP profile for fast unit tests."""
    return models.finalize_model_profile(
        dataclasses.replace(
            advisor.resolve_model_profile("qwen3.5-397b"),
            name="dense-small-gdn",
            num_layers=24,
            num_attention_layers=6,
            num_linear_layers=18,
            hidden_size=1024,
            intermediate_size=3584,
            num_attention_heads=8,
            num_kv_heads=2,
            linear_key_heads=16,
            linear_value_heads=16,
            num_experts=0,
            top_k=0,
            num_moe_layers=0,
            moe_intermediate_size=0,
            shared_expert_intermediate_size=0,
            has_attn_output_gate=False,
            weight_block_k=0,
            state_dtype="fp32",
            layer_families=("gqa", "gdn", "dense_mlp"),
        )
    )


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_floor_ordering_and_monotonicity_across_models(model_slug: str) -> None:
    """Verify band ordering and batch/context monotonicity across shipped presets."""
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    short_context = 8192
    long_context = 32768
    workload_small = build_preset_workload(
        model_slug,
        "decode",
        use_decode_layout=True,
        batch=4,
        context=short_context,
        osl=1,
    )
    assert workload_small.batch % decode_layout.dp == 0
    workload_large_batch = build_preset_workload(
        model_slug,
        "decode",
        use_decode_layout=True,
        batch=max(32, workload_small.batch * 2),
        context=short_context,
        osl=1,
    )
    workload_long_context = dataclasses.replace(workload_small, context=long_context)

    report_small = advisor.advise(model_slug, workload_small, "tpu7x")
    report_large_batch = advisor.advise(model_slug, workload_large_batch, "tpu7x")
    report_long_context = advisor.advise(model_slug, workload_long_context, "tpu7x")

    for report in (report_small, report_large_batch, report_long_context):
        for scope_est in report.scopes:
            if not scope_est.feasible:
                continue
            assert (
                scope_est.step_floor_strict_us
                <= scope_est.step_bound_us
                <= scope_est.step_upper_us
            )
            assert scope_est.step_achievable_us <= scope_est.step_achievable_upper_us

    small_per_op = scope_by_name(report_small, "per_op")
    large_per_op = scope_by_name(report_large_batch, "per_op")
    long_per_op = scope_by_name(report_long_context, "per_op")
    assert small_per_op.step_floor_strict_us < large_per_op.step_floor_strict_us
    assert small_per_op.step_floor_strict_us <= long_per_op.step_floor_strict_us


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
@pytest.mark.parametrize("phase", ["decode", "prefill", "verify", "mixed"])
def test_all_scopes_satisfy_band_ordering_and_empirical_bracket(
    model_slug: str,
    phase: advisor.Phase,
) -> None:
    """Verify full 5-band ordering across all shipped presets, phases, and scopes."""
    profile = advisor.resolve_model_profile(model_slug)
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    spec_tokens = (
        (decode_layout.spec_tokens or 3) if phase in ("verify", "mixed") else 0
    )
    chunk_size = 1024 if phase in ("prefill", "mixed") else 0
    pcp = (
        1
        if decode_layout.effective_execution == "ced"
        else (2 if phase in ("prefill", "mixed") else 1)
    )
    workload = build_preset_workload(
        model_slug,
        phase,
        use_decode_layout=True,
        batch=1 if phase == "prefill" else 16,
        isl=4096,
        chunk_size=chunk_size,
        spec_tokens=spec_tokens,
        pcp=pcp,
        layer_groups=(profile.num_layers,),
    )
    report = advisor.advise(profile, workload, "tpu7x")
    assert report.ranking_metric == "step_bound_us"
    assert tuple(scope_est.scope for scope_est in report.scopes) == ALL_SCOPES
    sfx = ", ced_boundary=20" if phase in ("prefill", "mixed") else ""
    dsv_infeasible = {
        "layer_group": "Layer groups cross active host-table or CED fusion break",
        "whole_step": (
            f"Whole-step fusion bounded by host-table break (layers=[1,14]){sfx}"
        ),
    }
    expected_infeasible = dsv_infeasible if model_slug == "deepseek-v4.1-flash" else {}
    assert {s.scope for s in report.scopes if not s.feasible} == set(
        expected_infeasible
    )
    for scope_est in report.scopes:
        if scope_est.scope in expected_infeasible:
            assert scope_est.reason == expected_infeasible[scope_est.scope]
            assert "fusion_break" in scope_est.blockers
        else:
            assert scope_est.feasible is True
    for scope_est in report.scopes:
        assert (
            scope_est.step_floor_strict_us
            <= scope_est.step_bound_us
            <= scope_est.step_achievable_us
            <= scope_est.step_achievable_upper_us
        )
        assert (
            scope_est.step_bound_us
            <= scope_est.step_upper_us
            <= scope_est.step_achievable_upper_us
        )
        assert scope_est.binding_unit in VALID_BINDING_UNITS


def test_measured_corpus_empirical_bracket() -> None:
    """Verify every public corpus point satisfies active rows and 5-point bracket."""
    document = json.loads(MEASURED_CORPUS_PATH.read_text(encoding="utf-8"))
    public_points = [
        point
        for point in document["points"]
        if point.get("provenance_kind") == "public_source"
    ]
    assert public_points
    for point in public_points:
        report = advisor.advise(
            str(point["model"]),
            _build_workload_from_point(point),
            str(point["chip"]),
        )
        assert report.ranking_metric == "step_bound_us"
        assert report.active_tokens == int(str(point["rows"]))
        target_scope = scope_by_name(report, str(point["scope"]))
        measured_step_us = float(str(point["step_time_us"]))
        assert (
            target_scope.step_floor_strict_us
            <= target_scope.step_bound_us
            <= target_scope.step_achievable_us
            <= measured_step_us
            <= target_scope.step_achievable_upper_us
        )
        assert (
            target_scope.step_bound_us
            <= target_scope.step_upper_us
            <= target_scope.step_achievable_upper_us
        )


def test_parallelism_objective_split_and_workload_fidelity() -> None:
    """Verify objective splits, empty layout verdict, and base_workload preservation."""
    split_result = advisor.compare_parallelism_candidates(
        "kimi-k3",
        [
            advisor.ParallelLayout(tp=1, ep=32, dp=1, dcp=32),
            advisor.ParallelLayout(tp=1, ep=32, dp=2, dcp=16),
        ],
        chip="tpu7x",
        base_workload=advisor.WorkloadSpec(batch=16, context=8192, objective="both"),
    )
    assert str(split_result["verdict"]).startswith("tie(objective_split:")

    empty_res = advisor.compare_parallelism_candidates("qwen3.5-397b", ())
    assert empty_res["verdict"] == "no_layouts_provided"
    assert empty_res["candidates"] == []

    custom_vmem_mib = 48.0
    custom_gap_us = 5.0
    spec_tokens = 3
    meas = specs.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xprof_xplane", "desc": "verify", "file": "v.pb"},
            "launch_gap_us": {"p50": 4.2, "p90": 6.4, "n": 20},
        },
        chip_name="tpu7x",
    )
    layout_a = advisor.ParallelLayout(tp=8, ep=8, dcp=4)
    layout_b = advisor.ParallelLayout(tp=16, ep=16, dcp=4)
    base_wl = advisor.WorkloadSpec(
        phase="verify",
        batch=8,
        context=4096,
        spec_tokens=spec_tokens,
        vmem_budget_mib=custom_vmem_mib,
        op_overhead_us=custom_gap_us,
        objective="both",
    )
    comp = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        (layout_a, layout_b),
        chip="tpu7x",
        base_workload=base_wl,
        measurements=meas,
    )
    rows = comp["candidates"]
    assert isinstance(rows, list)
    for row, layout in zip(rows, (layout_a, layout_b), strict=True):
        direct_wl = dataclasses.replace(
            base_wl,
            batch=base_wl.batch * layout.dp,
            isl=base_wl.context,
            osl=0,
            tp=layout.tp,
            ep=layout.ep,
            dp=layout.dp,
            pp=layout.pp,
            dcp=layout.dcp,
            pcp=layout.pcp,
            layer_groups=layout.layer_groups,
            objective="step",
        )
        direct_report = advisor.advise(
            "qwen3.5-397b", direct_wl, "tpu7x", measurements=meas
        )
        expected_step = float(direct_report.metrics["step_floor_us"]["value"])
        expected_tput = float(
            direct_report.metrics["throughput_tok_s_per_chip"]["value"]
        )
        assert row["step_floor_us"] == pytest.approx(expected_step, abs=0.01)
        assert row["throughput_tok_s_per_chip"] == pytest.approx(
            expected_tput, abs=0.01
        )


@pytest.mark.parametrize("source_mode", ["bundled", "inline_json"])
def test_public_calibration_loader_and_validation(
    tmp_path: Path, source_mode: str
) -> None:
    """Verify bundled prior loader semantics, confidence, and corrupt-JSON errors."""
    calibration_path = specs.public_calibration_path("tpu7x")
    assert calibration_path is not None
    assert calibration_path.is_file()
    raw_json = json.loads(calibration_path.read_text(encoding="utf-8"))
    assert raw_json["schema"] == constants.MEASUREMENTS_SCHEMA
    assert "launch_gap_us" in raw_json
    assert "step_time_us" not in raw_json
    for entry in raw_json.get("collectives", []):
        assert isinstance(entry, dict)
        assert "step_time_us" not in entry

    meas_arg: str | dict[str, object] = (
        "bundled" if source_mode == "bundled" else raw_json
    )
    meas_data = specs.load_measurements(meas_arg, chip_name="tpu7x")
    assert meas_data.source_kind == "architectural_prior"
    assert meas_data.step_time_us is None

    calibrated_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
        measurements=meas_arg,
    )
    assert calibrated_report.confidence == "prior_only"
    assert calibrated_report.metrics["launch_gap_us"]["tag"] == "ASSUMED"
    assert calibrated_report.metrics["collective_latency_us"]["tag"] == "ASSUMED"

    bad_calibration_file = tmp_path / "tpu7x_public.json"
    bad_calibration_file.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(errors.MegakernelConfigError, match="JSON object"):
        specs.load_measurements(bad_calibration_file, chip_name="tpu7x")


def test_measured_corpus_schema() -> None:
    """Verify measured_points.json exists and enforces advisor.measured_points.v2."""
    assert MEASURED_CORPUS_PATH.is_file()
    document = json.loads(MEASURED_CORPUS_PATH.read_text(encoding="utf-8"))
    assert document["schema"] == "advisor.measured_points.v2"
    points = document["points"]
    assert type(points) is list
    for point in points:
        assert REQUIRED_MEASURED_KEYS.issubset(point.keys())
        assert bool(str(point["id"]).strip())
        if point["provenance_kind"] == "public_source":
            assert REQUIRED_PUBLIC_SOURCE_KEYS.issubset(point.keys())
            assert str(point["source_url"]).startswith("https://")
            assert isinstance(point["source_quote"], str)
            assert point["source_quote"].strip()
            assert isinstance(point["rows_quote"], str)
            assert point["rows_quote"].strip()
            assert type(point["approximate"]) is bool
            assumptions = point["assumptions"]
            assert type(assumptions) is list
            assert assumptions
            assert all(isinstance(item, str) and item.strip() for item in assumptions)
        else:
            assert bool(str(point.get("job_id", "")).strip())
        assert int(str(point["n"])) >= 1
        assert float(str(point["step_time_us"])) > 0.0


def _assert_prefill_pcp_chips(
    chip: str,
    reference: advisor.ParallelLayout,
    layout: advisor.ParallelLayout,
) -> None:
    """Verify PCP ranks multiply physical chip count in prefill."""
    prefill_batch = 1
    prefill_isl = 1024
    expected_prefill_chips = 8
    prefill_wl = advisor.WorkloadSpec(
        phase="prefill", batch=prefill_batch, isl=prefill_isl, objective="both"
    )
    prefill_res = advisor.compare_parallelism_candidates(
        "qwen3.5-397b", (reference, layout), chip=chip, base_workload=prefill_wl
    )
    prefill_rows = prefill_res["candidates"]
    assert isinstance(prefill_rows, list)
    prefill_row = prefill_rows[1]
    assert prefill_row["chips"] == expected_prefill_chips
    expected_prefill_tput = (
        prefill_wl.batch * prefill_isl * layout.dp / expected_prefill_chips
    ) / (prefill_row["step_floor_us"] * 1e-6)
    assert prefill_row["throughput_tok_s_per_chip"] == pytest.approx(
        expected_prefill_tput, rel=1e-3
    )


@pytest.mark.parametrize(
    ("chip", "layout", "expected_chips"),
    [
        pytest.param(chip, layout, expected_chips, id=f"{chip}-{layout.label()}")
        for chip, layout, expected_chips in LAYOUT_CHIP_COMPARISON_CASES
    ],
)
def test_layout_comparison_rows_print_chips(
    chip: str, layout: advisor.ParallelLayout, expected_chips: int
) -> None:
    """Verify layout rows carry physical chip count and exact chip throughput."""
    reference = advisor.ParallelLayout(tp=8, ep=8)
    result = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        (reference, layout),
        chip=chip,
        base_workload=COMPARISON_WORKLOAD,
    )
    rows = result["candidates"]
    assert isinstance(rows, list)
    expected_labels = [
        vmem.format_effective_layout_label(
            dataclasses.replace(
                COMPARISON_WORKLOAD,
                tp=cand.tp,
                ep=cand.ep,
                dp=cand.dp,
                pp=cand.pp,
                dcp=cand.dcp,
                pcp=cand.pcp,
            )
        )
        for cand in (reference, layout)
    ]
    assert [row["layout"] for row in rows] == expected_labels
    cand_row = rows[1]
    assert cand_row["chips"] == expected_chips
    assert all(isinstance(row["chips"], int) and row["chips"] >= 1 for row in rows)
    if cand_row["hbm_fits"] and cand_row["valid"]:
        total_batch = max(1, COMPARISON_WORKLOAD.batch) * layout.dp
        stage_rep = advisor.advise(
            "qwen3.5-397b",
            dataclasses.replace(
                COMPARISON_WORKLOAD,
                batch=total_batch,
                isl=(
                    COMPARISON_WORKLOAD.isl
                    or COMPARISON_WORKLOAD.context
                    or specs.WorkloadSpec().isl
                ),
                tp=layout.tp,
                ep=layout.ep,
                dp=layout.dp,
                pp=layout.pp,
                dcp=layout.dcp,
                pcp=layout.pcp,
            ),
            chip,
        )
        stage_bound_us = scope_by_name(
            stage_rep, stage_rep.recommended_scope
        ).step_bound_us
        expected_tput = (total_batch / expected_chips) / (stage_bound_us * 1e-6)
        assert cand_row["throughput_tok_s_per_chip"] == pytest.approx(
            expected_tput, rel=1e-3
        )
    else:
        assert cand_row["throughput_tok_s_per_chip"] == 0.0
    if layout.pcp > 1:
        _assert_prefill_pcp_chips(chip, reference, layout)


@pytest.mark.parametrize("objective", ["step", "both", "throughput"])
def test_step_ranking_rejects_unequal_chip_layouts(
    objective: advisor.ObjectiveMode,
) -> None:
    """Step time is never ranked across layouts that use different chip counts."""
    base = dataclasses.replace(COMPARISON_WORKLOAD, objective=objective)
    four_chips = advisor.ParallelLayout(tp=8, ep=8)
    eight_chips = advisor.ParallelLayout(tp=16, ep=16)
    unequal = advisor.compare_parallelism_candidates(
        "qwen3.5-397b", (four_chips, eight_chips), chip="tpu7x", base_workload=base
    )
    rows = unequal["candidates"]
    assert isinstance(rows, list)
    assert all(bool(row["hbm_fits"]) and bool(row["valid"]) for row in rows)
    assert unequal["best_step_layout"] == ""
    best_per_chip = max(rows, key=lambda row: row["throughput_tok_s_per_chip"])
    assert unequal["best_throughput_layout"] == best_per_chip["layout"]
    if objective == "throughput":
        assert unequal["verdict"] == unequal["best_throughput_layout"]
    else:
        assert unequal["verdict"] == "not comparable"
    expected_pair = [4, 8]
    assert [row["chips"] for row in rows] == expected_pair

    equal = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        (
            advisor.ParallelLayout(tp=8, ep=8, dcp=4),
            advisor.ParallelLayout(tp=2, ep=8, dp=4),
        ),
        chip="tpu7x",
        base_workload=base,
    )
    equal_rows = equal["candidates"]
    assert isinstance(equal_rows, list)
    assert all(bool(row["hbm_fits"]) and bool(row["valid"]) for row in equal_rows)
    fastest = min(equal_rows, key=lambda row: row["step_floor_us"])
    assert equal["best_step_layout"] == fastest["layout"]
    assert equal["verdict"] != "not comparable"


def test_asymptotic_decode_intensity_and_vmem_fit_headroom() -> None:
    """Verify asymptotic intensity, VMEM fit headroom, critical weights, and ridge."""
    small_state = _small_dense_profile()
    r_b16 = advisor.advise(
        small_state,
        advisor.WorkloadSpec(phase="verify", batch=16, spec_tokens=3, tp=8),
        "tpu7x",
    )
    r_b128 = advisor.advise(
        small_state,
        advisor.WorkloadSpec(phase="verify", batch=128, spec_tokens=3, tp=8),
        "tpu7x",
    )
    assert r_b16.asymptotic_decode_intensity is not None
    assert r_b16.asymptotic_decode_intensity == r_b128.asymptotic_decode_intensity
    assert r_b16.asymptotic_decode_intensity < r_b16.ridge_dense_flop_per_byte
    assert r_b16.step_arithmetic_intensity < r_b16.asymptotic_decode_intensity

    assert r_b16.ridge_tokens == r_b128.ridge_tokens

    # Weight-only ridge_tokens tracks w_step without inflating with KV/state bytes.
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    q_b16 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=8, ep=8),
        "tpu7x",
    )
    q_b16_long = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, context=32768, tp=8, ep=8),
        "tpu7x",
    )
    q_b128 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=128, context=4096, tp=8, ep=8),
        "tpu7x",
    )
    assert q_b16_long.ridge_tokens <= q_b16.ridge_tokens
    b16_weight_gb = scope_by_name(q_b16, "per_op").step_weight_gb
    b128_weight_gb = scope_by_name(q_b128, "per_op").step_weight_gb
    routed_weight_ratio = b128_weight_gb / b16_weight_gb
    assert q_b128.ridge_tokens <= round(q_b16.ridge_tokens * routed_weight_ratio) + 1

    r_alias = advisor.advise(
        small_state,
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=2048, tp=8),
        "tpu7x",
    )
    r_no_alias = advisor.advise(
        small_state,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=2048,
            tp=8,
            vmem_alias=False,
            vmem_fit_headroom=True,
        ),
        "tpu7x",
    )
    r_no_alias_disp = advisor.advise(
        small_state,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=2048,
            tp=8,
            vmem_alias=False,
            vmem_fit_headroom=True,
            op_overhead_us=5.0,
        ),
        "tpu7x",
    )
    expected_vmem_mib = float(
        constants.DEFAULT_USABLE_VMEM_MIB - constants.CORE_LIMITS.fit_vmem_headroom_mib
    )
    assert r_alias.vmem_budget_mib == expected_vmem_mib
    assert r_no_alias.vmem_budget_mib == advisor.fit_vmem_budget_bytes() / (1 << 20)
    whole_alias = scope_by_name(r_alias, "whole_step")
    whole_no_alias = scope_by_name(r_no_alias, "whole_step")
    whole_dispatched = scope_by_name(r_no_alias_disp, "whole_step")
    assert whole_alias.num_vmem_splits == 1
    assert whole_no_alias.num_vmem_splits > 1
    assert whole_no_alias.critical_weight_gb is not None
    assert whole_dispatched.critical_weight_gb is not None
    assert whole_dispatched.critical_weight_gb > whole_no_alias.critical_weight_gb
    assert whole_dispatched.step_bound_us > whole_no_alias.step_bound_us


def _check_qwen_core_and_dense_scopes(
    qwen_bf16: advisor.ModelProfile,
    qwen_fp32: advisor.ModelProfile,
    small_dense: advisor.ModelProfile,
) -> None:
    """Assert core-gated vs physics-winner scopes across Qwen3.5 and small dense."""
    # Explicit state_dtype=fp32 stays outside_core_limits while whole_step remains
    # the physics winner; default state_dtype=bf16 satisfies core limits.
    r_fp32 = advisor.advise(
        qwen_fp32, advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8), "tpu7x"
    )
    assert r_fp32.recommended_scope == "whole_step"
    assert r_fp32.core_support == "outside_core_limits"
    assert r_fp32.core_ready is False
    assert r_fp32.core_ready_scope == "per_op"
    assert "kv_or_state_dtype_not_in_core" in r_fp32.core_blockers
    assert r_fp32.build_megakernel is True
    assert "hypothetical_best" not in r_fp32.to_dict()
    whole_fp32 = scope_by_name(r_fp32, "whole_step")
    assert whole_fp32.support == "outside_core_limits"
    assert "kv_or_state_dtype_not_in_core" in whole_fp32.blockers

    r_dec = advisor.advise(
        qwen_bf16, advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8), "tpu7x"
    )
    assert r_dec.recommended_scope == "whole_step"
    assert r_dec.core_support == "within_core_limits"
    assert r_dec.core_ready is True
    assert r_dec.core_blockers == ()
    assert r_dec.core_ready_scope == "whole_step"
    assert r_dec.recommended_moe_mode == "masked_on_chip"
    assert r_dec.build_megakernel is True
    assert scope_by_name(r_dec, "whole_step").support == "within_core_limits"

    r_b32 = advisor.advise(
        qwen_bf16, advisor.WorkloadSpec(phase="decode", batch=32, tp=8, ep=8), "tpu7x"
    )
    assert r_b32.recommended_scope == "whole_step"
    assert r_b32.core_ready is True
    assert r_b32.recommended_moe_mode == "grouped_on_chip"
    r_08_pre = advisor.advise(
        small_dense,
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=2048, tp=8),
        "tpu7x",
    )
    assert r_08_pre.recommended_scope == "whole_step"
    assert r_08_pre.core_support == "outside_core_limits"
    assert r_08_pre.core_ready_scope == "per_op"
    assert r_08_pre.recommended_moe_mode == "dense_mlp"


def _check_cliff_single_and_group_scopes(
    qwen_bf16: advisor.ModelProfile, large_dense: advisor.ModelProfile
) -> None:
    """Assert VMEM-cliff per_op, single_layer, and layer_group scopes are reachable."""
    # Derive VMEM-cliff batches dynamically from max_vmem_tokens + 1.
    cliff_base = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=1024,
        tp=8,
        moe_mode="masked_on_chip",
        moe_mode_explicit=True,
    )
    cliff_max_tok = scope_by_name(
        advisor.advise(qwen_bf16, cliff_base, "tpu7x"), "whole_step"
    ).max_vmem_tokens
    r_cliff_7x = advisor.advise(
        qwen_bf16, dataclasses.replace(cliff_base, batch=cliff_max_tok + 1), "tpu7x"
    )
    assert r_cliff_7x.recommended_scope == "per_op"
    assert scope_by_name(r_cliff_7x, "whole_step").num_vmem_splits > 1

    sat_base = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=2, dp=4, ep=8, tiles=Tiles()
    )
    sat_max_tok = scope_by_name(
        advisor.advise(qwen_bf16, sat_base, "tpu7x"), "whole_step"
    ).max_vmem_tokens
    r_ep8_sat = advisor.advise(
        qwen_bf16,
        dataclasses.replace(sat_base, batch=(sat_max_tok + 1) * sat_base.dp),
        "tpu7x",
    )
    assert r_ep8_sat.recommended_scope == "single_layer"
    assert r_ep8_sat.core_support == "outside_core_limits"
    assert r_ep8_sat.core_ready is False
    assert r_ep8_sat.core_ready_scope == "per_op"
    assert r_ep8_sat.recommended_moe_mode == "grouped_on_chip"

    r_llama_pre = advisor.advise(
        large_dense,
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=4096, tp=8),
        "tpu7x",
    )
    assert r_llama_pre.recommended_scope == "per_op"
    assert r_llama_pre.core_support == "baseline"
    assert r_llama_pre.core_ready is False
    assert r_llama_pre.recommended_moe_mode == "dense_mlp"
    assert r_llama_pre.build_megakernel is False

    r_stg = advisor.advise(
        qwen_bf16,
        advisor.WorkloadSpec(
            phase="prefill", batch=1, isl=4096, chunk_size=64, tp=1, pp=8
        ),
        "tpu7x",
    )
    assert r_stg.recommended_scope == "layer_group"
    assert r_stg.core_support == "outside_core_limits"
    r_seg = advisor.advise(
        qwen_bf16,
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, segment_layers=10),
        "tpu7x",
    )
    assert r_seg.recommended_scope == "layer_group"
    expected_ops_per_step = (qwen_bf16.num_layers // 10) * 3
    assert scope_by_name(r_seg, "layer_group").ops_per_step == expected_ops_per_step
    r_16k = advisor.advise(
        qwen_bf16,
        advisor.WorkloadSpec(phase="prefill", batch=8, isl=16384, tp=1, pp=8),
        "tpu7x",
    )
    assert r_16k.recommended_scope == "per_op"
    assert r_16k.build_megakernel is False


def test_all_four_fusion_scopes_reachable() -> None:
    """Prove `whole_step`, `single_layer`, `layer_group`, and `per_op` each win."""
    qwen_bf16 = advisor.resolve_model_profile("qwen3.5-397b")
    qwen_fp32 = dataclasses.replace(qwen_bf16, state_dtype="fp32")
    small_dense = _small_dense_profile()
    large_dense = models.finalize_model_profile(
        advisor.ModelProfile(
            name="dense-large-gqa",
            num_layers=126,
            hidden_size=16384,
            intermediate_size=53248,
            num_attention_heads=128,
            num_kv_heads=8,
            head_dim=128,
            weight_dtype="fp8",
            expert_dtype="fp8",
        )
    )
    _check_qwen_core_and_dense_scopes(qwen_bf16, qwen_fp32, small_dense)
    _check_cliff_single_and_group_scopes(qwen_bf16, large_dense)


def test_gain_split_sums_to_total_and_fact_part_ignores_priors() -> None:
    """Verify gain_fact_us invariance, per_op zero band, and signed boundary_cost."""
    model_profile = advisor.resolve_model_profile("qwen3.5-397b")
    workload = advisor.WorkloadSpec(phase="decode", batch=16, tp=8, dcp=4, ep=8)
    report = advisor.advise(model_profile, workload, "tpu7x")
    gain_fact_us = float(report.metrics["gain_fact_us"]["value"])
    gain_assumed_us = float(report.metrics["gain_assumed_us"]["value"])
    total_gain = float(report.metrics["compiler_proof_gain_us"]["value"])
    assert gain_fact_us > 0.0
    assert gain_assumed_us > 0.0
    assert total_gain == pytest.approx(gain_fact_us + gain_assumed_us, abs=0.01)
    assert report.metrics["compiler_proof_gain_us"]["tag"] == "ASSUMED"

    # Perturbing collective latency and launch gap must leave gain_fact_us identical.
    wl_no_dcp = advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8)
    zero_coll_chip = dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"), collective_latency_s=0.0
    )
    zero_coll = advisor.advise(model_profile, wl_no_dcp, zero_coll_chip)
    perturbed_meas = {
        "schema": constants.MEASUREMENTS_SCHEMA,
        "source": {"kind": "xprof_xplane", "desc": "perturbed", "file": "p.pb"},
        "launch_gap_us": {"p50": 15.0, "p90": 25.0, "n": 10},
    }
    perturbed = advisor.advise(
        model_profile, wl_no_dcp, "tpu7x", measurements=perturbed_meas
    )
    assert float(perturbed.metrics["gain_fact_us"]["value"]) == float(
        zero_coll.metrics["gain_fact_us"]["value"]
    )
    assert float(perturbed.metrics["gain_assumed_us"]["value"]) > float(
        zero_coll.metrics["gain_assumed_us"]["value"]
    )
    assert float(perturbed.metrics["boundary_cost_us"]["value"]) > float(
        zero_coll.metrics["boundary_cost_us"]["value"]
    )

    # When per_op wins, fusion gain bands must collapse strictly to [0.0, 0.0].
    large_dense = models.finalize_model_profile(
        advisor.ModelProfile(
            name="dense-large-gqa",
            num_layers=126,
            hidden_size=16384,
            intermediate_size=53248,
            num_attention_heads=128,
            num_kv_heads=8,
            head_dim=128,
            weight_dtype="fp8",
            expert_dtype="fp8",
        )
    )
    per_op_win = advisor.advise(
        large_dense,
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=4096, tp=8),
        "tpu7x",
    )
    assert per_op_win.recommended_scope == "per_op"
    for metric_key in (
        "boundary_cost_us",
        "gain_assumed_us",
        "compiler_proof_gain_us",
        "fusion_gain_max",
    ):
        assert per_op_win.metrics[metric_key]["value"] == 0.0
        assert per_op_win.metrics[metric_key]["band"] == [0.0, 0.0]

    # When fused scope has higher roof_floor_us yet wins via host_head_per_op_us,
    # boundary_cost_us preserves the signed negative physics delta.
    signed_wl = advisor.WorkloadSpec(
        phase="decode",
        batch=256,
        tp=8,
        ep=8,
        vmem_budget_mib=20,
        dispatch_regime="zero_floor",
        host_head_per_op_us=5000.0,
        host_head_fused_us=0.0,
    )
    signed_report = advisor.advise(model_profile, signed_wl, "tpu7x")
    per_op_est = scope_by_name(signed_report, "per_op")
    fastest_est = scope_by_name(signed_report, signed_report.recommended_scope)
    assert fastest_est.roof_floor_us > per_op_est.roof_floor_us
    assert fastest_est.step_bound_us < per_op_est.step_bound_us
    assert float(signed_report.metrics["boundary_cost_us"]["value"]) == pytest.approx(
        per_op_est.step_bound_us - fastest_est.step_bound_us, abs=0.05
    )


@pytest.mark.parametrize(
    "bad_layout",
    [pytest.param(layout, id=layout.label()) for layout in INVALID_SHARDING_LAYOUTS],
)
def test_invalid_sharding_returns_invalid_config(
    bad_layout: advisor.ParallelLayout,
) -> None:
    """Verify HBM-fitting invalid meshes pin recommended_scope and search."""
    model_profile = advisor.resolve_model_profile("qwen3.5-397b")
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        tp=bad_layout.tp,
        ep=bad_layout.ep,
        dp=bad_layout.dp,
        pp=bad_layout.pp,
        objective="both",
    )
    report = advisor.advise(model_profile, workload, "tpu7x")
    assert report.hbm_fits is True
    assert report.verdict.startswith("invalid_config(")
    assert report.recommended_scope == "per_op"
    assert report.build_megakernel is False

    search_res = advisor.search_layer_groups(model_profile, workload, "tpu7x")
    assert search_res.best is None
    assert all(not cand.feasible for cand in search_res.candidates)

    with pytest.raises(errors.MegakernelConfigError, match="dp_not_power_of_two"):
        advisor.advise(
            model_profile,
            advisor.WorkloadSpec(phase="decode", batch=24, tp=8, ep=8, dp=3),
            "tpu7x",
        )


def test_recommended_scope_metrics_and_hbm_oom_zero_tps() -> None:
    """Verify summary metrics follow recommended scope and zero out on HBM OOM."""
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    invalid_report = advisor.advise(
        qwen_profile, advisor.WorkloadSpec(phase="decode", batch=16, tp=2), "tpu7x"
    )
    assert invalid_report.verdict == "invalid_config(slice_topology_unsupported)"
    assert invalid_report.recommended_scope == "per_op"
    assert invalid_report.core_support == "baseline"
    assert invalid_report.core_ready is False
    assert invalid_report.core_blockers == ()
    assert invalid_report.core_ready_scope == "per_op"
    per_op_bad = scope_by_name(invalid_report, "per_op")
    assert float(invalid_report.metrics["step_floor_us"]["value"]) == pytest.approx(
        per_op_bad.step_bound_us, abs=0.01
    )
    assert float(invalid_report.metrics["throughput_tok_s_per_chip"]["value"]) == 0.0
    comparison_result = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        (advisor.ParallelLayout(tp=2, ep=1), advisor.ParallelLayout(tp=8, ep=8)),
        chip="tpu7x",
    )
    assert comparison_result["best_step_layout"] == "TP8 x EP8"
    assert comparison_result["best_throughput_layout"] == "TP8 x EP8"
    assert comparison_result["verdict"] == "TP8 x EP8"

    kimi_profile = advisor.resolve_model_profile("kimi-k3")
    rep_k3 = advisor.advise(
        kimi_profile,
        advisor.WorkloadSpec(phase="decode", batch=4, tp=32, ep=32),
        "tpu7x",
    )
    assert rep_k3.recommended_scope == "whole_step"
    assert rep_k3.core_support == "outside_core_limits"
    assert rep_k3.core_ready is False
    assert rep_k3.core_ready_scope == "per_op"
    assert len(rep_k3.core_blockers) >= 1
    whole_k3 = scope_by_name(rep_k3, "whole_step")
    assert float(rep_k3.metrics["step_floor_us"]["value"]) == pytest.approx(
        whole_k3.step_bound_us, abs=0.01
    )
    assert float(rep_k3.metrics["throughput_tok_s_per_chip"]["value"]) > 0.0

    rep_oom = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=4, tp=2, ep=2, dp=2),
        "tpu7x",
    )
    assert rep_oom.hbm_fits is False
    assert rep_oom.hbm_pool_overflow is True
    assert rep_oom.recommended_scope == "per_op"
    assert rep_oom.core_support == "baseline"
    assert rep_oom.core_ready is False
    assert rep_oom.core_blockers == ()
    assert rep_oom.core_ready_scope == "per_op"
    assert float(rep_oom.metrics["throughput_tok_s_per_chip"]["value"]) == 0.0


def test_hbm_fits_physical_vs_pool_overflow_cap() -> None:
    """Verify hbm_fits (1.00 OOM), pool overflow (0.92), and custom cap exposure."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    workload = advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8)
    chip = advisor.resolve_chip_spec("tpu7x")
    base_report = advisor.advise(profile, workload, chip)
    used_bytes = int(base_report.hbm_used_gb * 1e9)
    assert base_report.hbm_fits is True
    assert base_report.hbm_pool_overflow is False
    assert "hbm_pool_overflow" not in base_report.flags
    hbm_cap = constants.HBM_UTILIZATION_CAP
    assert hbm_cap == pytest.approx(0.92)
    assert workload.hbm_utilization_cap == pytest.approx(0.92)

    tight_cap_bytes = int(used_bytes / 0.95)
    tight_chip = dataclasses.replace(chip, hbm_capacity_bytes=tight_cap_bytes)
    overflow_report = advisor.advise(profile, workload, tight_chip)
    assert overflow_report.hbm_fits is True
    assert overflow_report.hbm_pool_overflow is True
    assert "hbm_pool_overflow" in overflow_report.flags
    assert float(overflow_report.metrics["throughput_tok_s_per_chip"]["value"]) > 0.0

    oom_cap_bytes = int(used_bytes * 0.95)
    oom_chip = dataclasses.replace(chip, hbm_capacity_bytes=oom_cap_bytes)
    oom_report = advisor.advise(profile, workload, oom_chip)
    assert oom_report.hbm_fits is False
    assert oom_report.hbm_pool_overflow is True
    assert "hbm_pool_overflow" in oom_report.flags
    assert oom_report.recommended_scope == "per_op"
    assert float(oom_report.metrics["throughput_tok_s_per_chip"]["value"]) == 0.0

    custom_cap = 0.45
    custom_report = advisor.advise(
        profile, dataclasses.replace(workload, hbm_utilization_cap=custom_cap), chip
    )
    assert custom_report.hbm_utilization_cap == pytest.approx(custom_cap)


def _qwen35_oracle_bytes_and_flops(
    model_profile: advisor.ModelProfile,
    workload: advisor.WorkloadSpec,
    chip_spec: advisor.ChipSpec,
    *,
    num_vmem_splits: int = 1,
) -> _Qwen35OracleTotals:
    """Compute independent single-read Qwen3.5 HBM bytes and grouped MoE FLOPs."""
    active_tokens = workload.batch
    eff_tp = workload.tp
    eff_ctx = workload.isl + workload.osl // 2
    nh_local = math.ceil(model_profile.num_attention_heads / eff_tp)
    kvh_local = math.ceil(model_profile.num_kv_heads / eff_tp)
    q_dim = nh_local * model_profile.head_dim
    attn_params = (
        model_profile.hidden_size * 2 * (q_dim + kvh_local * model_profile.head_dim)
        + model_profile.hidden_size * q_dim
    )
    vh_local = math.ceil(model_profile.linear_value_heads / eff_tp)
    kh_local = math.ceil(model_profile.linear_key_heads / eff_tp)
    z_dim = vh_local * model_profile.linear_value_dim
    qkv_lin = 2 * kh_local * model_profile.linear_key_dim + z_dim
    lin_params = model_profile.hidden_size * (qkv_lin + 2 * z_dim)
    shared_inter_local = math.ceil(
        model_profile.shared_expert_intermediate_size / eff_tp
    )
    shared_params = 3 * model_profile.hidden_size * shared_inter_local
    dense_params = (
        model_profile.num_attention_layers * attn_params
        + model_profile.num_linear_layers * lin_params
        + model_profile.num_moe_layers * shared_params
    )
    router_params = (
        model_profile.num_moe_layers
        * model_profile.hidden_size
        * model_profile.num_experts
    )
    weight_bytes_per_elem = constants.DTYPE_BYTES[model_profile.weight_dtype.lower()]
    expert_bytes_per_elem = constants.DTYPE_BYTES[
        (model_profile.expert_dtype or model_profile.weight_dtype).lower()
    ]
    kv_bytes_per_elem = constants.DTYPE_BYTES[model_profile.kv_dtype.lower()]
    state_bytes_per_elem = constants.DTYPE_BYTES[model_profile.state_dtype.lower()]
    w_static = (
        dense_params * weight_bytes_per_elem + router_params * constants.BF16_BYTES
    )

    experts_local = model_profile.num_experts // workload.ep
    ep_tp = math.gcd(workload.ep, eff_tp)
    i_exp_local = math.ceil(
        model_profile.moe_intermediate_size / max(1, eff_tp // ep_tp)
    )
    exp_params = 3 * model_profile.hidden_size * i_exp_local
    miss_prob = (1.0 - model_profile.top_k / model_profile.num_experts) ** active_tokens
    experts_hit = max(1.0, experts_local * (1.0 - miss_prob))
    w_routed = (
        model_profile.num_moe_layers * experts_hit * exp_params * expert_bytes_per_elem
    )
    step_weights_bytes = w_static + w_routed

    kv_bytes = (
        model_profile.num_attention_layers
        * active_tokens
        * eff_ctx
        * 2.0
        * kvh_local
        * model_profile.head_dim
        * kv_bytes_per_elem
    )
    lin_state_bytes = (
        2.0
        * model_profile.num_linear_layers
        * active_tokens
        * (
            z_dim * model_profile.linear_key_dim
            + qkv_lin * model_profile.linear_conv_kernel
        )
        * state_bytes_per_elem
    )
    act_bytes = (
        2.0
        * max(1, model_profile.residual_streams)
        * model_profile.num_layers
        * active_tokens
        * model_profile.hidden_size
        * constants.BF16_BYTES
    )
    tile_tokens = math.ceil(active_tokens / max(1, num_vmem_splits))
    tile_miss = (1.0 - model_profile.top_k / model_profile.num_experts) ** tile_tokens
    experts_hit_tile = max(1.0, experts_local * (1.0 - tile_miss))
    pairs_tile = (
        tile_tokens * model_profile.top_k * experts_local / model_profile.num_experts
    )
    avg_m_tile = pairs_tile / experts_hit_tile
    row_tile = chip_spec.matmul_row_tile(
        model_profile.expert_dtype or model_profile.weight_dtype
    )
    pad_factor = math.ceil(avg_m_tile / row_tile) * row_tile / avg_m_tile
    moe_padded_flops = (
        2.0
        * model_profile.num_moe_layers
        * active_tokens
        * model_profile.top_k
        * exp_params
        * (experts_local / model_profile.num_experts)
        * pad_factor
    )
    flops_kv = (
        2.0 * model_profile.num_attention_layers * eff_ctx * 2.0 * active_tokens * q_dim
    )
    flops_dense = 2.0 * active_tokens * (dense_params + router_params) + flops_kv
    return _Qwen35OracleTotals(
        step_weights_bytes=step_weights_bytes,
        state_act_bytes=act_bytes + kv_bytes + lin_state_bytes,
        dense_flops=flops_dense,
        moe_padded_flops=moe_padded_flops,
    )


def test_fastest_tiled_scope_arithmetic_intensity_streams_weights_once() -> None:
    """Verify fastest tiled scope arithmetic intensity streams weights once."""
    model_profile = advisor.resolve_model_profile("qwen3.5-397b")
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=128,
        tp=8,
        ep=8,
        vmem_budget_mib=20,
        dispatch_regime="unfused_eager",
    )
    chip_tpu7x = advisor.resolve_chip_spec("tpu7x")
    report = advisor.advise(model_profile, workload, chip_tpu7x)
    assert report.recommended_scope == "whole_step"
    best = scope_by_name(report, report.recommended_scope)
    assert best.num_vmem_splits > 1
    oracle = _qwen35_oracle_bytes_and_flops(
        model_profile, workload, chip_tpu7x, num_vmem_splits=best.num_vmem_splits
    )
    total_flops = oracle.dense_flops + oracle.moe_padded_flops
    single_read_ai = total_flops / (oracle.step_weights_bytes + oracle.state_act_bytes)
    multi_read_ai = total_flops / (
        best.num_vmem_splits * oracle.step_weights_bytes + oracle.state_act_bytes
    )
    ai_round_tol = 0.02
    assert report.step_arithmetic_intensity == pytest.approx(
        round(single_read_ai, 2), abs=ai_round_tol
    )
    assert report.step_arithmetic_intensity > 1.5 * multi_read_ai


def test_layer_group_search_returns_lowest_bound_feasible_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify search_layer_groups ranks partitions and skips saturation overhead."""
    prefill_role = advisor.DEPLOYMENT_PRESETS["kimi-k3"].prefill
    prefill_window_tokens = 512
    workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=prefill_window_tokens,
        osl=0,
        context=prefill_window_tokens,
        tp=prefill_role.tp,
        ep=prefill_role.ep,
        dp=prefill_role.dp,
        pp=prefill_role.pp,
        dcp=prefill_role.dcp,
        pcp=prefill_role.pcp,
        layer_groups=prefill_role.layer_groups,
        objective="both",
    )
    call_counts = _install_counting_eval(monkeypatch)
    search_res = advisor.search_layer_groups("kimi-k3", workload, "tpu7x")
    assert call_counts[0] <= 2 * len(search_res.candidates) + 1

    # Explicit moe_mode pinning restricts search to a single MoE pass per partition.
    call_counts[0] = 0
    explicit_res = advisor.search_layer_groups(
        "kimi-k3",
        dataclasses.replace(workload, moe_mode_explicit=True),
        "tpu7x",
    )
    assert call_counts[0] <= len(explicit_res.candidates) + 1

    # On decode with saturation preset + objective="both", skip saturation compare.
    call_counts[0] = 0
    dec_both = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=8, ep=8, objective="both"
    )
    q35_search = advisor.search_layer_groups("qwen3.5-397b", dec_both, "tpu7x")
    assert call_counts[0] <= 2 * len(q35_search.candidates) + 1
    assert search_res.best is not None
    assert search_res.best.num_groups == 1
    assert search_res.listed_step_bound_us is not None
    kimi_num_layers = advisor.resolve_model_profile("kimi-k3").num_layers
    per_layer = next(
        cand.step_bound_us
        for cand in search_res.candidates
        if cand.num_groups == kimi_num_layers
    )
    assert search_res.best.step_bound_us <= search_res.listed_step_bound_us <= per_layer
    assert search_res.best.step_bound_us < search_res.per_op_step_bound_us
    assert search_res.gap_vs_per_op_us > 0.0
    q35_per_layer = next(
        cand.step_bound_us
        for cand in q35_search.candidates
        if cand.num_groups == advisor.resolve_model_profile("qwen3.5-397b").num_layers
    )
    assert q35_search.best is not None
    assert (
        q35_search.best.step_bound_us <= q35_per_layer < q35_search.per_op_step_bound_us
    )
    assert q35_search.gap_vs_per_op_us > 0.0

    # At high PCP rank count in prefill, listed multi-group partitions also beat per_op.
    p32_wl = dataclasses.replace(workload, tp=32, ep=32, pcp=32)
    p32_res = advisor.search_layer_groups("kimi-k3", p32_wl, "tpu7x")
    p32_per_layer = next(
        cand.step_bound_us
        for cand in p32_res.candidates
        if cand.num_groups == kimi_num_layers
    )
    assert p32_res.best is not None
    assert p32_res.listed_step_bound_us is not None
    assert (
        p32_res.best.step_bound_us
        <= p32_res.listed_step_bound_us
        <= p32_per_layer
        < p32_res.per_op_step_bound_us
    )
    assert p32_res.gap_vs_per_op_us > 0.0
    assert "one fused kernel per group" in search_res.note
    assert "per_op" in search_res.note


def test_measured_per_op_step_and_coverage_set_whole_server_gain_basis() -> None:
    """Verify gain_basis requires per_op_step_us and step_coverage to be MEASURED."""
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=4,
        context=4096,
        tp=8,
        ep=8,
        dcp=4,
    )
    uncalibrated_report = advisor.advise("qwen3.5-397b", base_workload, "tpu7x")
    expected_estimate_basis = "fused_scope_device_estimate"
    expected_e2e_basis = "calibrated_whole_server_e2e"
    assert uncalibrated_report.gain_basis == expected_estimate_basis
    assert uncalibrated_report.metrics["gain_basis"]["value"] == expected_estimate_basis
    assert uncalibrated_report.metrics["per_op_step_us"]["tag"] == "ASSUMED"

    scope_affecting = {
        str(item["name"])
        for item in uncalibrated_report.unresolved_assumptions
        if item["affects"] == "scope"
    }
    assert scope_affecting <= VALID_SCOPE_ASSUMPTIONS
    unresolved_names = {
        str(item["name"]) for item in uncalibrated_report.unresolved_assumptions
    }
    for expected_name in (
        "per_op_step_us",
        "step_coverage",
        "host_head_us",
        "eta_hbm",
        "eta_dense",
        "decoding_sequences",
    ):
        assert expected_name in unresolved_names
    for item in uncalibrated_report.unresolved_assumptions:
        for required_key in (
            "name",
            "value",
            "band",
            "unit",
            "sensitivity_us",
            "affects",
            "how_to_settle",
        ):
            assert required_key in item

    only_step_workload = dataclasses.replace(base_workload, per_op_step_us=9500.0)
    only_step_report = advisor.advise("qwen3.5-397b", only_step_workload, "tpu7x")
    assert only_step_report.gain_basis == expected_estimate_basis
    assert only_step_report.metrics["per_op_step_us"]["tag"] == "MEASURED"

    calibrated_measurements = {
        "schema": constants.MEASUREMENTS_SCHEMA,
        "source": {
            "kind": "xprof_xplane",
            "file": "baseline_trace.xplane.pb",
            "image": "vllm-tpu:baseline-v1",
            "scope": "per_op",
        },
        "step_time_us": {"p50": 9500.0},
        "step_coverage": {"fused_eligible_fraction": 0.85},
        "host_head_us": {"p50": 4800.0, "p90": 5100.0, "n": 12},
    }
    calibrated_report = advisor.advise(
        "qwen3.5-397b",
        base_workload,
        "tpu7x",
        measurements=calibrated_measurements,
    )
    assert calibrated_report.gain_basis == expected_e2e_basis
    assert calibrated_report.metrics["gain_basis"]["value"] == expected_e2e_basis
    assert calibrated_report.metrics["per_op_step_us"]["tag"] == "MEASURED"
    assert (
        "vllm-tpu:baseline-v1" in calibrated_report.metrics["per_op_step_us"]["source"]
    )
    assert calibrated_report.metrics["calibrated_host_head_us"][
        "value"
    ] == pytest.approx(4800.0)


def test_asymptotic_decode_intensity_invariant_to_dcp_and_caps_dsa() -> None:
    """Verify asymptotic intensity DCP physics, DSA capping, and phase/spec rules."""
    # KV cache read bytes stay invariant to DCP when num_kv_heads >= tp.
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_tpu7x = advisor.resolve_chip_spec("tpu7x")
    wl_norep_d1 = advisor.WorkloadSpec(
        phase="decode", batch=16, context=4096, tp=2, ep=8, dp=4, dcp=1
    )
    wl_norep_d2 = advisor.WorkloadSpec(
        phase="decode", batch=16, context=4096, tp=2, ep=8, dp=4, dcp=2
    )
    ev_norep_d1 = evaluate_scopes_with_context(qwen_profile, wl_norep_d1, chip_tpu7x)
    ev_norep_d2 = evaluate_scopes_with_context(qwen_profile, wl_norep_d2, chip_tpu7x)
    r_norep_d1 = advisor.advise(qwen_profile, wl_norep_d1, chip_tpu7x)
    r_norep_d2 = advisor.advise(qwen_profile, wl_norep_d2, chip_tpu7x)
    assert (
        ev_norep_d2.scope_context.kv_cache_read_bytes
        == ev_norep_d1.scope_context.kv_cache_read_bytes
    )
    norep_state_bytes = (
        ev_norep_d1.scope_context.kv_cache_read_bytes
        + ev_norep_d1.scope_context.recurrent_state_rw_bytes
    )
    kv_proj_ai_delta = (
        abs(
            ev_norep_d2.scope_context.flops_dense
            - ev_norep_d1.scope_context.flops_dense
        )
        / norep_state_bytes
    )
    assert r_norep_d1.asymptotic_decode_intensity is not None
    assert r_norep_d2.asymptotic_decode_intensity == pytest.approx(
        r_norep_d1.asymptotic_decode_intensity,
        abs=round(kv_proj_ai_delta, 2) + 0.02,
    )

    # Scales UP with DCP when DCP eliminates KV or MLA replication.
    r_q35_d1 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=8, ep=8, dcp=1),
        "tpu7x",
    )
    r_q35_d4 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=8, ep=8, dcp=4),
        "tpu7x",
    )
    assert r_q35_d1.asymptotic_decode_intensity is not None
    assert r_q35_d4.asymptotic_decode_intensity is not None
    assert r_q35_d4.asymptotic_decode_intensity > r_q35_d1.asymptotic_decode_intensity

    kimi_profile = advisor.resolve_model_profile("kimi-k3")
    long_context = 100_000_000
    kimi_dcp1_report = advisor.advise(
        kimi_profile,
        advisor.WorkloadSpec(
            phase="decode", batch=4, context=long_context, tp=32, ep=32, dcp=1
        ),
        "tpu7x",
    )
    r_k3_d32 = advisor.advise(
        kimi_profile,
        advisor.WorkloadSpec(
            phase="decode", batch=4, context=long_context, tp=32, ep=32, dcp=32
        ),
        "tpu7x",
    )
    assert kimi_dcp1_report.asymptotic_decode_intensity is not None
    assert r_k3_d32.asymptotic_decode_intensity is not None
    assert (
        r_k3_d32.asymptotic_decode_intensity
        > kimi_dcp1_report.asymptotic_decode_intensity
    )

    # Caps DSA span at index_topk and satisfies step_AI <= asymp_AI at ctx=1e6.
    glm_profile = advisor.resolve_model_profile("glm-5.2")
    r_glm_1 = advisor.advise(
        glm_profile,
        advisor.WorkloadSpec(
            phase="decode", batch=4, context=32768, tp=16, ep=16, dcp=4
        ),
        "tpu7x",
    )
    r_glm_2 = advisor.advise(
        glm_profile,
        advisor.WorkloadSpec(
            phase="decode", batch=4, context=65536, tp=16, ep=16, dcp=4
        ),
        "tpu7x",
    )
    assert r_glm_1.asymptotic_decode_intensity is not None
    assert r_glm_2.asymptotic_decode_intensity is not None
    assert r_glm_2.asymptotic_decode_intensity < r_glm_1.asymptotic_decode_intensity

    r_glm_long = advisor.advise(
        glm_profile,
        advisor.WorkloadSpec(
            phase="decode", batch=4096, context=1_000_000, tp=16, ep=16, dcp=16
        ),
        "tpu7x",
    )
    assert r_glm_long.asymptotic_decode_intensity is not None
    assert (
        r_glm_long.step_arithmetic_intensity <= r_glm_long.asymptotic_decode_intensity
    )
    idx_score_ai = (
        2.0 * glm_profile.index_n_heads * glm_profile.index_head_dim
    ) / models.indexer_record_bytes(glm_profile.index_head_dim)
    assert r_glm_long.asymptotic_decode_intensity > idx_score_ai

    # Returns None for prefill/mixed; decode ignores spec_tokens.
    r_prefill = advisor.advise(
        glm_profile,
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=4096, tp=16, ep=16, dcp=16),
        "tpu7x",
    )
    r_mixed = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(
            phase="mixed", batch=8, isl=4096, chunk_size=512, tp=8, ep=8
        ),
        "tpu7x",
    )
    assert r_prefill.asymptotic_decode_intensity is None
    assert r_mixed.asymptotic_decode_intensity is None

    r_dec_s0 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, spec_tokens=0, tp=8, ep=8),
        "tpu7x",
    )
    r_dec_s3 = advisor.advise(
        qwen_profile,
        advisor.WorkloadSpec(phase="decode", batch=16, spec_tokens=3, tp=8, ep=8),
        "tpu7x",
    )
    assert r_dec_s3.asymptotic_decode_intensity == r_dec_s0.asymptotic_decode_intensity


def test_moe_mode_selection_falls_back_when_expert_dtype_empty() -> None:
    """Verify empty expert_dtype matches fp8 mode and per-op pricing, not bf16."""
    base_qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    bf16_row_tile = tpu7x_chip.matmul_row_tile("bf16")
    fp8_row_tile = tpu7x_chip.matmul_row_tile("fp8")
    # Choose batch so bf16_row_tile <= batch < fp8_row_tile: bf16 groups, fp8 masks.
    batch = bf16_row_tile
    assert bf16_row_tile <= batch < fp8_row_tile
    workload = advisor.WorkloadSpec(phase="decode", batch=batch, tp=8, ep=8)
    no_exp_dt = dataclasses.replace(base_qwen_profile, expert_dtype="")
    report = advisor.advise(no_exp_dt, workload, tpu7x_chip)
    explicit_report = advisor.advise(
        dataclasses.replace(base_qwen_profile, expert_dtype="fp8"),
        workload,
        tpu7x_chip,
    )
    explicit_bfloat16_report = advisor.advise(
        dataclasses.replace(base_qwen_profile, expert_dtype="bf16"),
        workload,
        tpu7x_chip,
    )
    assert report.recommended_moe_mode == "masked_on_chip"
    assert explicit_report.recommended_moe_mode == "masked_on_chip"
    assert explicit_bfloat16_report.recommended_moe_mode == "grouped_on_chip"
    fallback_scope = scope_by_name(report, "per_op")
    explicit_float8_scope = scope_by_name(explicit_report, "per_op")
    explicit_bfloat16_scope = scope_by_name(explicit_bfloat16_report, "per_op")
    assert fallback_scope.step_bound_us == explicit_float8_scope.step_bound_us
    assert fallback_scope.step_weight_gb == explicit_float8_scope.step_weight_gb
    assert explicit_bfloat16_scope.step_bound_us != explicit_float8_scope.step_bound_us
    assert (
        explicit_bfloat16_scope.step_weight_gb != explicit_float8_scope.step_weight_gb
    )


def test_mixed_phase_throughput_prices_decode_once_and_divides_by_pcp() -> None:
    """Verify mixed divides by active PCP while decode keeps effective_pcp=1."""
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_tpu7x = advisor.resolve_chip_spec("tpu7x")
    mixed_wl = advisor.WorkloadSpec(
        phase="mixed",
        batch=8,
        isl=1024,
        chunk_size=512,
        tp=8,
        ep=8,
        pcp=4,
    )
    report = advisor.advise(qwen_profile, mixed_wl, chip_tpu7x)
    recommended_estimate = scope_by_name(report, report.recommended_scope)
    decode_tokens = mixed_wl.batch
    chunk_tokens = mixed_wl.chunk_size // mixed_wl.pcp
    expected_tokens_per_chip = (
        (decode_tokens + chunk_tokens * mixed_wl.pcp)
        * chip_tpu7x.devices_per_chip
        / (mixed_wl.tp * mixed_wl.pp * mixed_wl.pcp)
    )
    expected_high = round(
        expected_tokens_per_chip / (recommended_estimate.step_bound_us * 1e-6), 2
    )
    tput_hi = float(report.metrics["throughput_tok_s_per_chip"]["band"][1])
    assert tput_hi == pytest.approx(expected_high, abs=0.02)

    decode_pcp_wl = advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pcp=2)
    dec_report = advisor.advise(qwen_profile, decode_pcp_wl, chip_tpu7x)
    dec_rec = scope_by_name(dec_report, dec_report.recommended_scope)
    dec_tokens_per_chip = (
        decode_pcp_wl.batch
        * chip_tpu7x.devices_per_chip
        / (decode_pcp_wl.tp * decode_pcp_wl.pp)
    )
    expected_dec_high = round(dec_tokens_per_chip / (dec_rec.step_bound_us * 1e-6), 2)
    dec_tput_hi = float(dec_report.metrics["throughput_tok_s_per_chip"]["value"])
    assert dec_tput_hi == pytest.approx(expected_dec_high, abs=0.02)


def test_search_layer_groups_marks_hbm_oom_candidates_infeasible() -> None:
    """Verify search_layer_groups clears bound on HBM-OOM candidates."""
    tiny_hbm_chip = dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"), hbm_capacity_bytes=1 << 20
    )
    workload = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=8, ep=8, layer_groups=(60,)
    )
    search_res = advisor.search_layer_groups("qwen3.5-397b", workload, tiny_hbm_chip)
    assert search_res.best is None
    assert search_res.listed_step_bound_us is None
    assert search_res.gap_vs_per_op_us == 0.0
    assert all(not cand.feasible for cand in search_res.candidates)


def test_uncalibrated_how_to_settle_mentions_no_unlanded_cli_flags() -> None:
    """Verify verdict how_to_settle and step_coverage sources avoid CLI flags."""
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    for item in report.unresolved_assumptions:
        hint = str(item["how_to_settle"])
        assert "--" not in hint
        assert "advisor calibrate" not in hint
    step_cov_source = str(report.metrics["step_coverage"]["source"])
    assert "--" not in step_cov_source
    assert "advisor calibrate" not in step_cov_source


def test_advise_matches_evaluate_scopes_with_measurements_ring_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify advise shares evaluate_scopes_with_context once with evaluate_scopes."""
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    workload = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=8, ep=8, moe_mode_explicit=True
    )
    meas = advisor.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xprof_xplane", "desc": "ring", "file": "ring.pb"},
            "ring_plan": {"dense_slots": 4, "expert_slots": 3},
        },
        chip_name="tpu7x",
    )
    expected_scopes = advisor.evaluate_scopes(
        qwen_profile, workload, "tpu7x", measurements=meas
    )

    call_counts = _install_counting_eval(monkeypatch)
    report = advisor.advise(qwen_profile, workload, "tpu7x", measurements=meas)
    assert call_counts[0] == 1
    assert report.scopes == expected_scopes
    whole = scope_by_name(report, "whole_step")
    expected_dense_slots = 4
    expected_expert_slots = 3
    assert whole.selected_dense_slots == expected_dense_slots
    assert whole.selected_expert_slots == expected_expert_slots


@pytest.mark.parametrize(
    ("model_slug", "mode"),
    [
        (slug, mode)
        for slug in sorted(advisor.MODEL_PRESETS)
        for mode in ("decode", "prefill", "pp_decode")
    ],
)
def test_scope_assumption_sensitivities_match_roofline_upper_deltas(
    model_slug: str,
    mode: str,
) -> None:
    """Verify boundary hop and collective call sensitivities match roofline."""
    profile = advisor.resolve_model_profile(model_slug)
    chip_tpu7x = advisor.resolve_chip_spec("tpu7x")
    if mode == "pp_decode":
        fitting_pp = next(
            pp_stages
            for pp_stages in (8, 16, 32)
            if pp_stages <= profile.num_layers
            and advisor.advise(
                profile,
                advisor.WorkloadSpec(
                    phase="decode", batch=16, tp=1, ep=1, pp=pp_stages
                ),
                chip_tpu7x,
            ).metrics["fits_hbm"]["value"]
        )
        workload = advisor.WorkloadSpec(
            phase="decode", batch=16, tp=1, ep=1, pp=fitting_pp
        )
    elif mode == "prefill":
        workload = build_preset_workload(
            model_slug, "prefill", per_replica_batch=1, isl=4096
        )
    else:
        workload = build_preset_workload(
            model_slug, "decode", use_decode_layout=True, batch=16
        )

    report = advisor.advise(profile, workload, chip_tpu7x)
    by_name = {
        str(item["name"]): float(str(item["sensitivity_us"]))
        for item in report.unresolved_assumptions
    }
    evaluated, _ = _assert_boundary_sync_sensitivity_matches_fd(
        f"{model_slug}/{mode}", profile, workload, chip_tpu7x, report
    )
    if mode == "pp_decode":
        assert by_name["boundary_sync_hop_factor"] > 0.0

    est_with_coll, _ = evaluate_scopes_for_context(
        evaluated.scope_context,
        profile,
        evaluated.eval_workload,
        upper_priors=(True, True),
    )
    est_without_coll, _ = evaluate_scopes_for_context(
        evaluated.scope_context,
        profile,
        evaluated.eval_workload,
        upper_priors=(True, False),
    )
    expected_coll_delta = round(
        est_with_coll[0].step_upper_us - est_without_coll[0].step_upper_us, 2
    )
    if expected_coll_delta > 0.0:
        assert by_name["per_op_collective_call_factor"] == pytest.approx(
            expected_coll_delta, abs=FOUR_FIELD_ROUND_TOL_US
        )
    else:
        assert by_name.get("per_op_collective_call_factor", 0.0) == 0.0


def _try_advise(
    profile: advisor.ModelProfile,
    workload: advisor.WorkloadSpec,
    chip: advisor.ChipSpec,
) -> advisor.AdvisorReport | None:
    """Run `advisor.advise` and return `None` when `MegakernelConfigError` is raised."""
    try:
        return advisor.advise(profile, workload, chip)
    except errors.MegakernelConfigError:
        return None


def _collect_band_violations(label: str, report: advisor.AdvisorReport) -> list[str]:
    """Return descriptions of any numeric metric lying outside its stated band."""
    issues: list[str] = []
    for name, metric in report.metrics.items():
        band = metric.get("band")
        val = metric.get("value")
        if (
            isinstance(band, Sequence)
            and not isinstance(band, (str, bytes))
            and len(band) == BAND_LEN
            and all(
                isinstance(bound, (int, float)) and not isinstance(bound, bool)
                for bound in band
            )
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            low_bound = float(band[0])
            high_bound = float(band[1])
            band_low, band_high = (
                min(low_bound, high_bound),
                max(low_bound, high_bound),
            )
            if not (
                band_low - TWO_FIELD_ROUND_TOL_US
                <= float(val)
                <= band_high + TWO_FIELD_ROUND_TOL_US
            ):
                issues.append(
                    f"{label} {name}: value={val} outside "
                    f"band={[low_bound, high_bound]}"
                )
    return issues


def _collect_invalid_config_issues(
    case_label: str,
    rep: advisor.AdvisorReport,
    expected_moe: str,
) -> list[str]:
    """Return any scope, rationale, or non-zero gain leakage on an invalid config."""
    zero_metrics = (
        "compiler_proof_gain_us",
        "compiler_proof_gain_pct",
        "gain_fact_us",
        "gain_assumed_us",
        "fusion_gain_max",
        "expected_gain_max",
        "achievable_gain_pct",
        "boundary_cost_us",
        "dispatch_bubble_gain_us",
        "throughput_tok_s_per_chip",
    )
    disallowed_tags = ("whole_step (", "layer_group (", "single_layer (")
    issues: list[str] = []
    if rep.recommended_scope != "per_op":
        issues.append(f"{case_label}: scope={rep.recommended_scope}")
    if rep.build_megakernel is not False:
        issues.append(f"{case_label}: build={rep.build_megakernel}")
    if "hypothetical_best" in rep.to_dict():
        issues.append(f"{case_label}: unexpected hypothetical_best key")
    if (
        rep.core_support != "baseline"
        or rep.core_ready is not False
        or rep.core_blockers != ()
        or rep.core_ready_scope != "per_op"
    ):
        issues.append(
            f"{case_label}: core=({rep.core_support}, {rep.core_ready}, "
            f"{rep.core_blockers}, {rep.core_ready_scope})"
        )
    if rep.recommended_moe_mode != expected_moe:
        issues.append(
            f"{case_label}: moe_mode={rep.recommended_moe_mode} != {expected_moe}"
        )
    if any(tag in rep.rationale for tag in disallowed_tags):
        issues.append(f"{case_label}: rationale={rep.rationale!r}")
    for metric_name in zero_metrics:
        val = abs(float(rep.metrics[metric_name]["value"]))
        if val > TWO_FIELD_ROUND_TOL_US:
            issues.append(f"{case_label} {metric_name}={val}")
    return issues


def test_gain_split_within_total() -> None:
    """Verify zero-hop factual gain never exceeds total gain and sums cleanly."""
    chip_default = case_chips()[0][1]
    cases: list[tuple[str, advisor.ModelProfile, advisor.WorkloadSpec]] = [
        (label, profile, workload)
        for label, _, profile, _, _, workload in iter_case_grid()
    ]
    tiled_q35_wl = advisor.WorkloadSpec(
        phase="decode",
        batch=128,
        tp=8,
        ep=8,
        vmem_budget_mib=20.0,
        dispatch_regime="unfused_eager",
    )
    cases.append(
        (
            "qwen3.5-397b/decode/tiled_vmem20",
            advisor.resolve_model_profile("qwen3.5-397b"),
            tiled_q35_wl,
        )
    )
    violations: list[str] = []
    for label, profile, workload in cases:
        rep = advisor.advise(profile, workload, chip_default)
        fact = float(rep.metrics["gain_fact_us"]["value"])
        assumed = float(rep.metrics["gain_assumed_us"]["value"])
        total = float(rep.metrics["compiler_proof_gain_us"]["value"])
        if not (-TWO_FIELD_ROUND_TOL_US <= fact <= total + TWO_FIELD_ROUND_TOL_US):
            violations.append(f"{label}: fact={fact} not in [0, {total}]")
        if assumed < -TWO_FIELD_ROUND_TOL_US:
            violations.append(f"{label}: assumed={assumed} < 0")
        if abs((fact + assumed) - total) > THREE_FIELD_ROUND_TOL_US:
            violations.append(f"{label}: fact={fact} + assumed={assumed} != {total}")
    assert not violations, (
        f"Gain split violations ({len(violations)}): {violations[:5]}"
    )


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_invalid_config_reports_no_gain(model_slug: str) -> None:
    """Verify invalid meshes report per_op scope, zero gains, and clear rationale."""
    chip_default = case_chips()[0][1]
    invalid_meshes: tuple[tuple[int, int], ...] = (
        (3, 1),
        (7, 1),
        (64, 1),
        (64, 64),
        (4, 4),
    )
    profile = advisor.resolve_model_profile(model_slug)
    expected_moe = "dense_mlp" if profile.num_moe_layers == 0 else "grouped_in_hbm"
    checked = 0
    violations: list[str] = []
    for tp_val, ep_val in invalid_meshes:
        workload = advisor.WorkloadSpec(phase="decode", batch=16, tp=tp_val, ep=ep_val)
        rep = _try_advise(profile, workload, chip_default)
        if rep is None or not rep.verdict.startswith("invalid_config"):
            continue
        checked += 1
        violations.extend(
            _collect_invalid_config_issues(
                f"{model_slug} tp={tp_val} ep={ep_val}", rep, expected_moe
            )
        )
    assert checked >= 1, f"{model_slug}: no invalid_config case exercised"
    assert not violations, (
        f"Invalid config gain/scope violations ({len(violations)}): {violations[:5]}"
    )


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
@pytest.mark.parametrize("phase", ["decode", "prefill", "verify", "mixed"])
def test_compare_parallelism_matches_advise(
    model_slug: str,
    phase: advisor.Phase,
) -> None:
    """Verify compare_parallelism_candidates matches direct advise across presets."""
    chip_default = case_chips()[0][1]
    prefill_like = frozenset({"prefill", "mixed"})
    profile = advisor.resolve_model_profile(model_slug)
    preset_axes = dict(case_layouts(model_slug, phase))["preset"]
    ctx_val = 16384 if phase in prefill_like else 0
    template = case_workload(phase, preset_axes, context=ctx_val, osl=2048)
    layout = advisor.ParallelLayout(
        tp=template.tp,
        ep=template.ep,
        dp=template.dp,
        pp=template.pp,
        dcp=template.dcp,
        pcp=template.pcp,
    )
    per_replica = dataclasses.replace(
        template, batch=max(1, template.batch // template.dp)
    )
    res = advisor.compare_parallelism_candidates(
        profile, [layout], chip=chip_default, base_workload=per_replica
    )
    direct = advisor.advise(
        profile, dataclasses.replace(template, objective="step"), chip_default
    )
    rows = res["candidates"]
    assert isinstance(rows, list)
    row = rows[0]
    label = f"{model_slug}/{phase}"
    cmp_step = float(row["step_floor_us"])
    dir_step = float(direct.metrics["step_floor_us"]["value"])
    assert abs(cmp_step - dir_step) <= TWO_FIELD_ROUND_TOL_US, (
        f"{label} step_floor_us: {cmp_step} vs {dir_step}"
    )
    cmp_tput = float(row["throughput_tok_s_per_chip"])
    dir_tput = float(direct.metrics["throughput_tok_s_per_chip"]["value"])
    assert abs(cmp_tput - dir_tput) <= TWO_FIELD_ROUND_TOL_US, (
        f"{label} throughput: {cmp_tput} vs {dir_tput}"
    )
    assert row["recommended_scope"] == direct.recommended_scope, label


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_entry_points_reject_same_inputs(model_slug: str) -> None:
    """Verify advise and search_layer_groups reject invalid layer_groups identically."""
    chip_default = case_chips()[0][1]
    max_core_rank = 16
    profile = advisor.resolve_model_profile(model_slug)
    core_layout = minimal_valid_core_layout(
        advisor.DEPLOYMENT_PRESETS[model_slug].decode, max_rank=max_core_rank
    )
    core_axes = {
        "tp": core_layout.tp,
        "ep": core_layout.ep,
        "dp": core_layout.dp,
        "pp": 1,
        "dcp": 1,
        "pcp": 1,
    }
    wl_bad = dataclasses.replace(
        case_workload("decode", core_axes), layer_groups=(10, 10)
    )
    with pytest.raises(
        errors.MegakernelConfigError, match="Invalid parallelism, layers, or dtype"
    ) as advise_exc:
        advisor.advise(profile, wl_bad, chip_default)
    with pytest.raises(
        errors.MegakernelConfigError, match="Invalid parallelism, layers, or dtype"
    ) as search_exc:
        advisor.search_layer_groups(profile, wl_bad, chip_default)
    assert advise_exc.value.args == search_exc.value.args


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
@pytest.mark.parametrize("phase", ["decode", "verify"])
def test_unused_axis_keeps_throughput_per_chip(
    model_slug: str,
    phase: advisor.Phase,
) -> None:
    """Verify decode/verify ignore pcp for both advise and parallelism comparison."""
    chip_default = case_chips()[0][1]
    max_core_rank = 16
    profile = advisor.resolve_model_profile(model_slug)
    core_layout = minimal_valid_core_layout(
        advisor.DEPLOYMENT_PRESETS[model_slug].decode, max_rank=max_core_rank
    )
    core_axes = {
        "tp": core_layout.tp,
        "ep": core_layout.ep,
        "dp": core_layout.dp,
        "pp": 1,
        "dcp": 1,
        "pcp": 1,
    }
    wl_pcp1 = case_workload(phase, core_axes, pcp=1)
    wl_pcp2 = dataclasses.replace(wl_pcp1, pcp=2)
    rep_pcp1 = advisor.advise(profile, wl_pcp1, chip_default)
    rep_pcp2 = advisor.advise(profile, wl_pcp2, chip_default)
    label = f"{model_slug}/{phase}"
    assert not rep_pcp2.verdict.startswith("invalid_config"), (
        f"{label}: pcp=2 verdict={rep_pcp2.verdict}"
    )
    assert rep_pcp1.recommended_scope == rep_pcp2.recommended_scope, label
    tput1 = float(rep_pcp1.metrics["throughput_tok_s_per_chip"]["value"])
    tput2 = float(rep_pcp2.metrics["throughput_tok_s_per_chip"]["value"])
    assert abs(tput1 - tput2) <= TWO_FIELD_ROUND_TOL_US, label
    lay1 = advisor.ParallelLayout(
        tp=core_layout.tp, ep=core_layout.ep, dp=core_layout.dp, pcp=1
    )
    lay2 = advisor.ParallelLayout(
        tp=core_layout.tp, ep=core_layout.ep, dp=core_layout.dp, pcp=2
    )
    comp = advisor.compare_parallelism_candidates(
        profile, [lay1, lay2], chip=chip_default, base_workload=wl_pcp1
    )
    rows = comp["candidates"]
    assert isinstance(rows, list)
    row1, row2 = rows
    assert row1["chips"] == row2["chips"], label
    cmp_tput1 = float(row1["throughput_tok_s_per_chip"])
    cmp_tput2 = float(row2["throughput_tok_s_per_chip"])
    assert abs(cmp_tput1 - cmp_tput2) <= TWO_FIELD_ROUND_TOL_US, label
    wl_single_p2 = case_workload(
        phase,
        {"tp": 1, "ep": 1, "dp": 1, "pp": 1, "dcp": 1, "pcp": 1},
        pcp=2,
    )
    rep_single_p2 = advisor.advise(profile, wl_single_p2, chip_default)
    assert not any(
        row.get("name") == "eta_ici" for row in rep_single_p2.unresolved_assumptions
    ), label


def test_metric_values_inside_bands() -> None:
    """Verify all metric values sit inside bands and OOM throughput avoids blanks."""
    chip_default = case_chips()[0][1]
    violations: list[str] = []
    for label, _, profile, _, _, workload in iter_case_grid():
        rep = advisor.advise(profile, workload, chip_default)
        violations.extend(_collect_band_violations(label, rep))

    custom_eff = advisor.EfficiencySpec(
        eta_hbm=0.95, eta_dense=0.95, eta_moe_grouped=0.95, eta_ici=0.95
    )
    custom_chips = (
        ("lat12", dataclasses.replace(chip_default, collective_latency_s=12.0e-6)),
        ("lat0", dataclasses.replace(chip_default, collective_latency_s=0.0)),
    )
    tiny_chip = dataclasses.replace(chip_default, hbm_capacity_bytes=1 << 30)
    huge_batch = 100000
    for slug in sorted(advisor.MODEL_PRESETS):
        profile = advisor.resolve_model_profile(slug)
        preset_axes = dict(case_layouts(slug, "decode"))["preset"]
        wl_eff = case_workload("decode", preset_axes, efficiency=custom_eff)
        violations.extend(
            _collect_band_violations(
                f"{slug}/custom_eff", advisor.advise(profile, wl_eff, chip_default)
            )
        )
        wl_dec = case_workload("decode", preset_axes)
        for chip_label, custom_chip in custom_chips:
            violations.extend(
                _collect_band_violations(
                    f"{slug}/{chip_label}",
                    advisor.advise(profile, wl_dec, custom_chip),
                )
            )
        for oom_label, oom_wl, oom_chip in (
            (
                "tiny_hbm",
                case_workload("decode", preset_axes, objective="throughput"),
                tiny_chip,
            ),
            (
                "huge_batch",
                case_workload(
                    "decode", preset_axes, batch=huge_batch, objective="throughput"
                ),
                chip_default,
            ),
        ):
            rep_oom = advisor.advise(profile, oom_wl, oom_chip)
            if rep_oom.rationale.rstrip().endswith("best_throughput_layout=") or (
                "; best_throughput_layout=;" in rep_oom.rationale
            ):
                violations.append(
                    f"{slug}/{oom_label} empty best_throughput_layout: "
                    f"{rep_oom.rationale!r}"
                )
    assert not violations, (
        f"Metric band / OOM rationale violations ({len(violations)}): {violations[:5]}"
    )


@pytest.mark.parametrize(
    ("model_slug", "workload"),
    [
        pytest.param(
            "glm-5.2",
            advisor.WorkloadSpec(
                phase="mixed", tp=16, ep=16, dcp=16, batch=8, isl=1024, chunk_size=512
            ),
            id="glm-5.2/mixed",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(
                phase="decode", tp=8, ep=8, batch=128, vmem_budget_mib=20.0
            ),
            id="qwen3.5-397b/decode_tiled",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(
                phase="decode", tp=1, pp=8, ep=1, batch=512, vmem_budget_mib=16.0
            ),
            id="qwen3.5-397b/pp8_tiled",
        ),
    ],
)
def test_sensitivities_match_finite_differences(
    model_slug: str,
    workload: advisor.WorkloadSpec,
) -> None:
    """Verify boundary sync sensitivities match roofline finite differences."""
    chip_default = case_chips()[0][1]
    profile = advisor.resolve_model_profile(model_slug)
    report = advisor.advise(profile, workload, chip_default)
    _assert_boundary_sync_sensitivity_matches_fd(
        model_slug, profile, workload, chip_default, report
    )


@pytest.mark.parametrize(
    ("model_slug", "workload", "expected_features"),
    [
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(phase="decode", tp=1, ep=8, dp=8, batch=16, isl=4096),
            frozenset(),
            id="qwen3.5-397b/dp8_ep8",
        ),
        pytest.param(
            "qwen3.5-397b",
            advisor.WorkloadSpec(phase="prefill", tp=1, ep=1, pp=8, batch=1, isl=1024),
            frozenset({"call_factor"}),
            id="qwen3.5-397b/pp8_prefill",
        ),
        pytest.param(
            "glm-5.2",
            advisor.WorkloadSpec(
                phase="decode", tp=16, ep=16, dcp=16, batch=16, isl=4096
            ),
            frozenset({"call_factor", "above_ar_only"}),
            id="glm-5.2/tp16_ep16_dcp16",
        ),
    ],
)
def test_collective_sensitivities_match_finite_differences(
    model_slug: str,
    workload: advisor.WorkloadSpec,
    expected_features: frozenset[str],
) -> None:
    """Verify collective sensitivities match roofline finite differences."""
    chip_default = case_chips()[0][1]
    lo_us, hi_us = chip_default.collective_latency_us_bracket
    chip_lo = dataclasses.replace(chip_default, collective_latency_s=lo_us * 1e-6)
    chip_hi = dataclasses.replace(chip_default, collective_latency_s=hi_us * 1e-6)
    profile = advisor.resolve_model_profile(model_slug)
    rep = advisor.advise(profile, workload, chip_default)
    by_name = {
        str(item["name"]): float(str(item["sensitivity_us"]))
        for item in rep.unresolved_assumptions
    }
    assert "collective_latency_us" in by_name, model_slug
    assert by_name["collective_latency_us"] > 0.0, model_slug
    if "call_factor" not in expected_features:
        assert "per_op_collective_call_factor" not in by_name, model_slug
    ev_lo = evaluate_scopes_with_context(profile, workload, chip_lo)
    ev_hi = evaluate_scopes_with_context(profile, workload, chip_hi)
    s_lo, _ = evaluate_scopes_for_context(
        ev_lo.scope_context,
        profile,
        ev_lo.eval_workload,
        upper_priors=(False, False),
    )
    s_hi, _ = evaluate_scopes_for_context(
        ev_hi.scope_context,
        profile,
        ev_hi.eval_workload,
        upper_priors=(False, False),
    )
    fd_total = (s_hi[0].comm_us + s_hi[0].fill_drain_us + s_hi[0].chain_us) - (
        s_lo[0].comm_us + s_lo[0].fill_drain_us + s_lo[0].chain_us
    )
    assert (
        abs(by_name["collective_latency_us"] - fd_total) <= FOUR_FIELD_ROUND_TOL_US
    ), f"{model_slug}: {by_name['collective_latency_us']} vs {fd_total}"
    if "above_ar_only" in expected_features:
        ar_only_us = (
            ev_lo.scope_context.num_ar * ev_lo.scope_context.ar_hops * (hi_us - lo_us)
        )
        assert by_name["collective_latency_us"] > ar_only_us, model_slug


def test_microbatch_unequal_splits_boundary_sync_matches_roofline_fd() -> None:
    """Verify unequal microbatch VMEM splits preserve tiled sync boundaries in FD."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    expected_unequal_splits = 3
    expected_two_call_ops = 6
    default_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=175,
        tp=8,
        ep=8,
        max_rows_per_call=120,
        vmem_budget_mib=20.0,
    )
    default_report = advisor.advise(profile, default_workload, chip)
    default_whole = scope_by_name(default_report, "whole_step")
    assert default_whole.num_vmem_splits == expected_unequal_splits
    assert default_whole.ops_per_step == expected_two_call_ops
    evaluated_default, default_deltas = _roofline_boundary_sync_fd_deltas(
        profile, default_workload, chip
    )
    predicted_whole_sync_us = (
        _scope_sync_boundaries(
            default_whole,
            evaluated_default.scope_context,
        )
        * constants.BOUNDARY_SYNC_HOP_FACTOR
        * (chip.collective_latency_s * 1e6)
    )
    assert (
        abs(predicted_whole_sync_us - default_deltas["whole_step"])
        <= FOUR_FIELD_ROUND_TOL_US
    )

    fused_workload = dataclasses.replace(default_workload, op_overhead_us=150.0)
    fused_report = advisor.advise(profile, fused_workload, chip)
    assert fused_report.recommended_scope == "whole_step"
    _assert_boundary_sync_sensitivity_matches_fd(
        "qwen3.5-397b/microbatch_unequal_splits",
        profile,
        fused_workload,
        chip,
        fused_report,
    )


@pytest.mark.parametrize(
    ("uncapped_workload", "row_cap"),
    [
        pytest.param(
            advisor.WorkloadSpec(
                phase="verify",
                batch=8,
                spec_tokens=3,
                context=4096,
                tp=8,
                ep=8,
                layer_groups=(30, 30),
                max_rows_per_call=0,
            ),
            19,
            id="verify-s3-cap19",
        ),
        pytest.param(
            advisor.WorkloadSpec(
                phase="decode",
                batch=32,
                context=4096,
                tp=8,
                ep=8,
                segment_layers=10,
                max_rows_per_call=0,
            ),
            16,
            id="decode-seg10-cap16",
        ),
    ],
)
def test_max_rows_per_call_caps_layer_group_scope(
    uncapped_workload: advisor.WorkloadSpec,
    row_cap: int,
) -> None:
    """Verify max_rows_per_call caps layer_group max_vmem_tokens via advise."""
    qwen_profile = advisor.resolve_model_profile("qwen3.5-397b")
    tokens_per_request = (
        (1 + uncapped_workload.spec_tokens)
        if uncapped_workload.phase == "verify"
        else 1
    )
    expected_cap = (row_cap // tokens_per_request) * tokens_per_request
    uncapped = scope_by_name(
        advisor.advise(qwen_profile, uncapped_workload, "tpu7x"), "layer_group"
    )
    assert uncapped.feasible
    assert uncapped.max_vmem_tokens > expected_cap

    capped_report = advisor.advise(
        qwen_profile,
        dataclasses.replace(uncapped_workload, max_rows_per_call=row_cap),
        "tpu7x",
    )
    capped = scope_by_name(capped_report, "layer_group")
    assert capped.max_vmem_tokens == expected_cap
    assert capped.num_vmem_splits == math.ceil(
        capped_report.active_tokens / expected_cap
    )


def test_max_rows_per_call_microbatches_layer_group_ops_and_step() -> None:
    """Verify max_rows_per_call microbatches layer_group ops_per_step and step time."""
    profile = models.resolve_model_profile("qwen3.5-397b")
    chip_tpu7x = advisor.resolve_chip_spec("tpu7x")
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=128,
        tp=8,
        ep=8,
        segment_layers=10,
        max_rows_per_call=16,
    )
    single_call_workload = dataclasses.replace(base_workload, batch=16)
    single_call_report = advisor.advise(profile, single_call_workload, chip_tpu7x)
    microbatched_report = advisor.advise(profile, base_workload, chip_tpu7x)
    single_lg = scope_by_name(single_call_report, "layer_group")
    micro_lg = scope_by_name(microbatched_report, "layer_group")
    num_calls = 8
    assert micro_lg.num_vmem_splits == num_calls
    assert micro_lg.ops_per_step == num_calls * single_lg.ops_per_step
    assert micro_lg.step_bound_us == pytest.approx(
        round(num_calls * single_lg.step_bound_us, 2), abs=0.05
    )

    default_capped = advisor.advise(
        profile,
        advisor.WorkloadSpec(
            phase="decode",
            batch=128,
            tp=8,
            ep=8,
            max_rows_per_call=16,
        ),
        chip_tpu7x,
    )
    default_lg = scope_by_name(default_capped, "layer_group")
    default_ws = scope_by_name(default_capped, "whole_step")
    expected_default_ops = 24
    assert default_lg.num_vmem_splits == num_calls
    assert default_lg.ops_per_step == default_ws.ops_per_step == expected_default_ops


def test_prefill_ignores_inactive_dcp_while_decode_honors_it() -> None:
    """Verify prefill DCP matches DCP=1 across layout, VMEM, step, and eta_ici."""
    base_prefill = advisor.WorkloadSpec(
        phase="prefill", batch=1, isl=2048, tp=8, ep=8, dcp=1
    )
    dcp4_prefill = dataclasses.replace(base_prefill, dcp=4)
    rep_d1 = advisor.advise("kimi-k3", base_prefill, "tpu7x")
    rep_d4 = advisor.advise("kimi-k3", dcp4_prefill, "tpu7x")
    assert rep_d1.layout == rep_d4.layout == "TP8 x EP8"
    assert rep_d1.per_token_vmem_bytes == rep_d4.per_token_vmem_bytes
    assert [s.step_bound_us for s in rep_d1.scopes] == [
        s.step_bound_us for s in rep_d4.scopes
    ]
    assert [a for a in rep_d1.unresolved_assumptions if a["name"] == "eta_ici"] == [
        a for a in rep_d4.unresolved_assumptions if a["name"] == "eta_ici"
    ]

    prefill_tp1_dcp4 = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="prefill", batch=1, isl=1024, tp=1, ep=1, dcp=4),
        "tpu7x",
    )
    assert prefill_tp1_dcp4.layout == "TP1"
    with pytest.raises(errors.MegakernelConfigError, match="dcp_not_dividing_tp"):
        advisor.advise(
            "kimi-k3",
            advisor.WorkloadSpec(phase="decode", batch=4, tp=2, ep=2, dcp=4),
            "tpu7x",
        )

    prefill_rec = advisor.recommend_parallelism(
        advisor.resolve_model_profile("kimi-k3"),
        "tpu7x",
        options=advisor.ParallelismSearchOptions(phase="prefill"),
    )
    assert prefill_rec.dcp == 1

    dec_d1 = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=8, ep=8, dcp=1),
        "tpu7x",
    )
    dec_d4 = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=8, ep=8, dcp=4),
        "tpu7x",
    )
    assert dec_d1.layout == "TP8 x EP8"
    assert dec_d4.layout == "TP8 x EP8 x DCP4"
    assert dec_d4.per_token_vmem_bytes <= dec_d1.per_token_vmem_bytes
    assert any(item["name"] == "eta_ici" for item in dec_d4.unresolved_assumptions)


def test_pipeline_parallel_e2e_step_floor_throughput_and_gpipe_prefill() -> None:
    """Verify PP>1 scales end-to-end latency/throughput and unchunked GPipe prefill."""
    comp = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        (advisor.ParallelLayout(tp=1, ep=1, pp=8), advisor.ParallelLayout(tp=8, ep=8)),
        chip="tpu7x",
        base_workload=advisor.WorkloadSpec(
            phase="decode", batch=16, context=4096, objective="both"
        ),
    )
    rows = comp["candidates"]
    assert isinstance(rows, list)
    pp8_row = next(r for r in rows if r["layout"] == "PP8")
    tp8_row = next(r for r in rows if r["layout"] == "TP8 x EP8")

    pp8_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    pp8_rec = scope_by_name(pp8_report, pp8_report.recommended_scope)
    pp8_e2e_us = float(pp8_report.metrics["step_floor_us"]["value"])
    assert 7.0 * pp8_rec.step_bound_us < pp8_e2e_us < 8.0 * pp8_rec.step_bound_us
    assert "60 layers + 7 handoffs" in pp8_report.metrics["step_floor_us"]["source"]
    summary_text = text_format.format_advisor_summary(pp8_report)
    assert "End-to-End Pipeline Step Floor:" in summary_text
    assert "(scope lines above are 1 stage)" in summary_text
    assert pp8_row["step_floor_us"] > 6.5 * tp8_row["step_floor_us"]
    assert pp8_row["throughput_tok_s_per_chip"] == pytest.approx(
        (16 / int(pp8_row["chips"])) / (pp8_rec.step_bound_us * 1e-6), rel=1e-2
    )

    qwen64 = dataclasses.replace(
        advisor.resolve_model_profile("qwen3.5-397b"),
        name="qwen3.5-64l",
        num_layers=64,
        num_attention_layers=16,
        num_linear_layers=48,
        num_moe_layers=64,
    )
    pp8_64 = advisor.advise(
        qwen64,
        advisor.WorkloadSpec(phase="decode", batch=16, context=4096, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    pp8_64_rec = scope_by_name(pp8_64, pp8_64.recommended_scope)
    pp8_64_e2e = float(pp8_64.metrics["step_floor_us"]["value"])
    assert 7.9 * pp8_64_rec.step_bound_us < pp8_64_e2e < 8.0 * pp8_64_rec.step_bound_us
    assert "64 layers + 7 handoffs" in pp8_64.metrics["step_floor_us"]["source"]

    mb1 = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=4096,
            tp=1,
            ep=1,
            pp=8,
            chunk_size=0,
            microbatches=1,
        ),
        "tpu7x",
    )
    mb8 = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=4096,
            tp=1,
            ep=1,
            pp=8,
            chunk_size=0,
            microbatches=8,
        ),
        "tpu7x",
    )
    mb1_rec = scope_by_name(mb1, mb1.recommended_scope)
    mb8_rec = scope_by_name(mb8, mb8.recommended_scope)
    assert "60 layers + 7 handoffs" in mb1.metrics["step_floor_us"]["source"]
    assert "+ 7 slowest-stage slots" in mb8.metrics["step_floor_us"]["source"]
    mb1_64 = advisor.advise(
        qwen64,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=4096,
            tp=1,
            ep=1,
            pp=8,
            chunk_size=0,
            microbatches=1,
        ),
        "tpu7x",
    )
    mb8_64 = advisor.advise(
        qwen64,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=4096,
            tp=1,
            ep=1,
            pp=8,
            chunk_size=0,
            microbatches=8,
        ),
        "tpu7x",
    )
    mb8_64_rec = scope_by_name(mb8_64, mb8_64.recommended_scope)
    mb8_64_e2e = float(mb8_64.metrics["step_floor_us"]["value"])
    mb1_64_e2e = float(mb1_64.metrics["step_floor_us"]["value"])
    assert mb8_64_e2e - mb1_64_e2e == pytest.approx(
        7.0 * mb8_64_rec.step_bound_us, abs=0.5
    )
    assert (
        14.5 * mb8_64_rec.step_bound_us < mb8_64_e2e < 15.0 * mb8_64_rec.step_bound_us
    )
    mb8_tput = float(mb8.metrics["throughput_tok_s_per_chip"]["value"])
    mb1_tput = float(mb1.metrics["throughput_tok_s_per_chip"]["value"])
    tpu7x_devices = advisor.resolve_chip_spec("tpu7x").devices_per_chip
    mb8_tokens_per_chip = (4096 * tpu7x_devices) / 8
    mb1_tokens_per_chip = (8 * 4096 * tpu7x_devices) / 8
    assert mb8_tput == pytest.approx(
        mb8_tokens_per_chip / (mb8_rec.step_bound_us * 1e-6), rel=1e-3
    )
    assert mb1_tput == pytest.approx(
        mb1_tokens_per_chip / (mb1_rec.step_bound_us * 1e-6), rel=1e-3
    )
    mb1_single = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=4096,
            tp=1,
            ep=1,
            pp=8,
            chunk_size=0,
            microbatches=1,
        ),
        "tpu7x",
    )
    assert mb8_tput == pytest.approx(
        float(mb1_single.metrics["throughput_tok_s_per_chip"]["value"]), rel=1e-3
    )


def test_ridge_tokens_is_batch_invariant_and_uses_expert_compute_rate() -> None:
    """Verify full-weight dual-rate ridge_tokens stays invariant over decode batch."""
    for slug, tp_d, ep_d, dcp_d in (
        ("qwen3.5-397b", 8, 8, 1),
        ("kimi-k3", 32, 32, 32),
        ("glm-5.2", 16, 16, 8),
    ):
        ridges = {
            advisor.advise(
                slug,
                advisor.WorkloadSpec(
                    phase="decode", batch=batch_sz, tp=tp_d, ep=ep_d, dcp=dcp_d
                ),
                "tpu7x",
            ).ridge_tokens
            for batch_sz in (1, 16, 64, 128)
        }
        assert len(ridges) == 1

    base_chip = advisor.resolve_chip_spec("tpu7x")
    slow_expert_chip = dataclasses.replace(
        base_chip,
        bf16_flops_per_s=200e12,
        fp8_flops_per_s=200e12,
    )
    fast_expert_chip = dataclasses.replace(
        base_chip,
        bf16_flops_per_s=200e12,
        fp8_flops_per_s=800e12,
    )
    mixed_dtype_prof = advisor.resolve_model_profile(
        "kimi-k3", weight_dtype="bf16", expert_dtype="fp8", act_dtype="fp8"
    )
    wl = advisor.WorkloadSpec(phase="decode", batch=16, tp=32, ep=32, dcp=32)
    r_slow_exp = advisor.advise(mixed_dtype_prof, wl, slow_expert_chip)
    r_fast_exp = advisor.advise(mixed_dtype_prof, wl, fast_expert_chip)
    assert r_fast_exp.ridge_tokens > r_slow_exp.ridge_tokens


def test_search_layer_groups_searches_moe_modes_when_unpinned() -> None:
    """Verify unpinned search_layer_groups finds grouped_on_chip on intra-host DP."""
    wl_unpinned = advisor.WorkloadSpec(
        phase="decode", batch=600, context=32768, tp=2, dp=4, ep=8
    )
    wl_grouped = dataclasses.replace(
        wl_unpinned, moe_mode="grouped_on_chip", moe_mode_explicit=True
    )
    unpinned_res = advisor.search_layer_groups("qwen3.5-397b", wl_unpinned, "tpu7x")
    grouped_res = advisor.search_layer_groups("qwen3.5-397b", wl_grouped, "tpu7x")
    assert unpinned_res.best is not None
    assert grouped_res.best is not None
    assert unpinned_res.best.step_bound_us == grouped_res.best.step_bound_us
    assert unpinned_res.best.max_vmem_tokens == grouped_res.best.max_vmem_tokens


def test_gain_fact_excludes_per_op_collective_overlap_and_emits_assumption() -> None:
    """Verify overlapped per_op collective savings move from gain_fact_us to priors."""
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=4, tp=8, ep=8),
        "tpu7x",
    )
    fact_us = float(report.metrics["gain_fact_us"]["value"])
    assumed_us = float(report.metrics["gain_assumed_us"]["value"])
    proof_us = float(report.metrics["compiler_proof_gain_us"]["value"])
    max_unoverlapped_fact_us = 10.0
    assert fact_us < max_unoverlapped_fact_us
    assert fact_us + assumed_us == pytest.approx(proof_us, abs=0.01)

    overlap_item = next(
        (
            item
            for item in report.unresolved_assumptions
            if item["name"] == "per_op_collective_overlap"
        ),
        None,
    )
    assert overlap_item is not None
    assert overlap_item["unit"] == "us"
    assert overlap_item["affects"] == "gain"
    overlap_val = float(str(overlap_item["value"]))
    min_overlap_us = 50.0
    assert overlap_val > min_overlap_us
    assert overlap_item["band"] == [0.0, overlap_val]
    assert overlap_item["sensitivity_us"] == overlap_val


def test_auto_launch_gap_prior_band_floor_is_zero() -> None:
    """Verify uncalibrated auto dispatch_regime emits [0.0, 8.0] launch_gap_us band."""
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    expected_auto_gap_us = 2.0
    assert report.metrics["launch_gap_us"]["value"] == expected_auto_gap_us
    assert report.metrics["launch_gap_us"]["band"] == [0.0, 8.0]
    gap_item = next(
        item
        for item in report.unresolved_assumptions
        if item["name"] == "launch_gap_us"
    )
    assert gap_item["value"] == expected_auto_gap_us
    assert gap_item["band"] == [0.0, 8.0]


def test_non_overlapped_fastest_scope_preserves_gain_fact_without_overlap() -> None:
    """Verify overlap counterfactual only fires on single-pass multi-layer fusion."""
    splits_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=600, tp=8, ep=8),
        "tpu7x",
    )
    min_split_fact_us = 100.0
    assert float(splits_report.metrics["gain_fact_us"]["value"]) > min_split_fact_us
    assert float(splits_report.metrics["gain_assumed_us"]["value"]) == 0.0
    assert all(
        item["name"] != "per_op_collective_overlap"
        for item in splits_report.unresolved_assumptions
    )

    pp_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    assert pp_report.recommended_scope == "layer_group"
    assert float(pp_report.metrics["gain_fact_us"]["value"]) > 1.0
    assert float(pp_report.metrics["gain_assumed_us"]["value"]) == 0.0
    assert pp_report.metrics["compiler_proof_gain_us"]["tag"] == "DERIVED"
    assert pp_report.metrics["gain_assumed_us"]["tag"] == "DERIVED"
    assert all(
        item["name"] != "per_op_collective_overlap"
        for item in pp_report.unresolved_assumptions
    )

    for workload in (
        advisor.WorkloadSpec(phase="decode", batch=2048, tp=8, ep=8),
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=256,
            context=4096,
            chunk_size=256,
            tp=8,
            ep=8,
        ),
    ):
        per_op_report = advisor.advise("kimi-k3", workload, "tpu7x")
        assert per_op_report.recommended_scope == "per_op"
        assert float(per_op_report.metrics["gain_fact_us"]["value"]) == 0.0
        assert float(per_op_report.metrics["gain_assumed_us"]["value"]) == 0.0
        assert all(
            item["name"] != "per_op_collective_overlap"
            for item in per_op_report.unresolved_assumptions
        )


def test_measured_collectives_preserve_overlap_when_per_op_step_unmeasured() -> None:
    """Verify measured AR keeps overlap ASSUMED until per_op step is measured."""
    ar_bytes = 16 * advisor.resolve_model_profile("qwen3.5-397b").hidden_size * 2
    measurements = specs.MeasurementsData(
        source_desc="ar-only-measured",
        collective_calls=(
            specs.CollectiveCall(
                path="xla",
                op="all-reduce",
                group_size=8,
                bytes=ar_bytes,
                latency_us=1.2,
                n=1,
            ),
            specs.CollectiveCall(
                path="in_kernel",
                op="all-reduce",
                group_size=8,
                bytes=ar_bytes,
                latency_us=1.0,
                n=1,
            ),
        ),
    )
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
        measurements=measurements,
    )
    assert report.recommended_scope == "whole_step"
    assert report.metrics["collective_call_us_xla"]["tag"] == "MEASURED"
    assert report.metrics["collective_call_us_in_kernel"]["tag"] == "MEASURED"
    overlap_item = next(
        (
            item
            for item in report.unresolved_assumptions
            if item["name"] == "per_op_collective_overlap"
        ),
        None,
    )
    min_overlap_us = 50.0
    assert overlap_item is not None
    assert float(str(overlap_item["value"])) > min_overlap_us
    assert report.metrics["compiler_proof_gain_us"]["tag"] == "ASSUMED"
    assert report.metrics["gain_assumed_us"]["tag"] == "ASSUMED"

    settled_measurements = specs.MeasurementsData(
        source_desc="ar-and-per-op-measured",
        per_op_step_us=12000.0,
        collective_calls=(
            specs.CollectiveCall(
                path="xla",
                op="all-reduce",
                group_size=8,
                bytes=ar_bytes,
                latency_us=8.0,
                n=1,
            ),
            specs.CollectiveCall(
                path="in_kernel",
                op="all-reduce",
                group_size=8,
                bytes=ar_bytes,
                latency_us=5.0,
                n=1,
            ),
        ),
    )
    settled_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
        measurements=settled_measurements,
    )
    assert settled_report.recommended_scope == "whole_step"
    assert settled_report.metrics["collective_call_us_xla"]["tag"] == "MEASURED"
    assert settled_report.metrics["collective_call_us_in_kernel"]["tag"] == "MEASURED"
    assert settled_report.metrics["per_op_step_us"]["tag"] == "MEASURED"
    assert settled_report.metrics["compiler_proof_gain_us"]["tag"] == "DERIVED"
    assert settled_report.metrics["gain_assumed_us"]["tag"] == "MEASURED"
    assert all(
        item["name"] != "per_op_collective_overlap"
        for item in settled_report.unresolved_assumptions
    )


def test_explicit_grouped_moe_falls_back_on_cross_slice_and_microbatch_label() -> None:
    """Verify ICI-slice explicit grouped holds and cross-slice DCN falls back."""
    ici_multi_host = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            tp=16,
            dp=2,
            ep=32,
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    assert ici_multi_host.recommended_scope == "whole_step"
    assert ici_multi_host.recommended_moe_mode == "grouped_on_chip"

    cross_slice_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=256,
            tp=16,
            dp=16,
            ep=256,
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    assert cross_slice_report.recommended_scope == "whole_step"
    assert cross_slice_report.recommended_moe_mode == "masked_on_chip"

    mb_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=4096,
            tp=8,
            ep=8,
            pp=1,
            chunk_size=0,
            microbatches=8,
        ),
        "tpu7x",
    )
    mb_summary = text_format.format_advisor_summary(mb_report)
    assert "End-to-End Microbatch Step Floor:" in mb_summary
    assert "(scope lines above are 1 microbatch)" in mb_summary
    assert "End-to-End Pipeline Step Floor:" not in mb_summary


def test_ridge_tokens_invariant_across_context_for_mixed_prefill_and_dense() -> None:
    """Verify ridge_tokens uses weight matmuls only, invariant to context length."""
    for phase in ("decode", "prefill", "mixed"):
        ridges: set[int] = set()
        for context_len in (1024, 4096, 32768, 131072):
            if phase == "decode":
                workload = specs.WorkloadSpec(
                    phase="decode", batch=16, context=context_len, tp=8, ep=8
                )
            elif phase == "prefill":
                workload = specs.WorkloadSpec(
                    phase="prefill",
                    batch=1,
                    context=context_len,
                    isl=256,
                    chunk_size=256,
                    tp=8,
                    ep=8,
                )
            else:
                workload = specs.WorkloadSpec(
                    phase="mixed",
                    batch=16,
                    context=context_len,
                    isl=256,
                    chunk_size=256,
                    tp=8,
                    ep=8,
                )
            report = advisor.advise("qwen3.5-397b", workload, "tpu7x")
            ridges.add(report.ridge_tokens)
        assert ridges == {7532}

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
    dense_ridges = {
        advisor.advise(
            dense_profile,
            specs.WorkloadSpec(tp=8, context=context_len),
            "tpu7x",
        ).ridge_tokens
        for context_len in (1024, 4096, 32768)
    }
    assert dense_ridges == {311}


def test_single_pp_microbatched_unchunked_prefill_scales_e2e_step_floor() -> None:
    """Verify unchunked prefill with microbatches > 1 scales E2E floor on pp >= 1."""
    base_wl = specs.WorkloadSpec(
        phase="prefill", batch=8, isl=4096, chunk_size=0, microbatches=8
    )
    single_mb_wl = dataclasses.replace(base_wl, microbatches=1)

    pp8_single = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(single_mb_wl, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    pp8_multi = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(base_wl, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    tp8_single = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(single_mb_wl, tp=8, ep=8, pp=1),
        "tpu7x",
    )
    tp8_multi = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(base_wl, tp=8, ep=8, pp=1),
        "tpu7x",
    )

    pp8_single_stage = scope_by_name(
        pp8_single, pp8_single.recommended_scope
    ).step_bound_us
    pp8_stage = scope_by_name(pp8_multi, pp8_multi.recommended_scope).step_bound_us
    tp8_single_stage = scope_by_name(
        tp8_single, tp8_single.recommended_scope
    ).step_bound_us
    tp8_stage = scope_by_name(tp8_multi, tp8_multi.recommended_scope).step_bound_us
    assert (
        7 * pp8_single_stage
        < float(pp8_single.metrics["step_floor_us"]["value"])
        < 8 * pp8_single_stage
    )
    assert (
        14 * pp8_stage
        < float(pp8_multi.metrics["step_floor_us"]["value"])
        < 15 * pp8_stage
    )
    assert tp8_multi.metrics["step_floor_us"]["value"] == pytest.approx(
        8 * tp8_stage, abs=0.2
    )
    assert tp8_single.metrics["step_floor_us"]["value"] == pytest.approx(
        tp8_single_stage, abs=0.2
    )
    assert (
        "end-to-end 8-microbatch roofline floor"
        in tp8_multi.metrics["step_floor_us"]["source"]
    )
    qwen64 = dataclasses.replace(
        advisor.resolve_model_profile("qwen3.5-397b"),
        name="qwen3.5-64l",
        num_layers=64,
        num_attention_layers=16,
        num_linear_layers=48,
        num_moe_layers=64,
    )
    pp8_64_single = advisor.advise(
        qwen64,
        dataclasses.replace(base_wl, batch=1, microbatches=1, tp=1, ep=1, pp=8),
        "tpu7x",
    )
    pp8_64_multi = advisor.advise(
        qwen64, dataclasses.replace(base_wl, tp=1, ep=1, pp=8), "tpu7x"
    )
    pp8_64_stage = scope_by_name(
        pp8_64_multi, pp8_64_multi.recommended_scope
    ).step_bound_us
    pp8_64_multi_e2e = float(pp8_64_multi.metrics["step_floor_us"]["value"])
    pp8_64_single_e2e = float(pp8_64_single.metrics["step_floor_us"]["value"])
    assert pp8_64_multi_e2e - pp8_64_single_e2e == pytest.approx(
        7 * pp8_64_stage, abs=0.5
    )
    assert 14.5 * pp8_64_stage < pp8_64_multi_e2e < 15.0 * pp8_64_stage

    compared = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        [
            models.ParallelLayout(tp=1, ep=1, pp=8),
            models.ParallelLayout(tp=8, ep=8, pp=1),
        ],
        chip="tpu7x",
        base_workload=base_wl,
    )
    candidate_rows = cast(
        "list[specs.ParallelismComparisonRow]", compared["candidates"]
    )
    rows = {row["layout"]: row for row in candidate_rows}
    assert rows["PP8"]["step_floor_us"] == pp8_multi.metrics["step_floor_us"]["value"]
    assert (
        rows["TP8 x EP8"]["step_floor_us"]
        == tp8_multi.metrics["step_floor_us"]["value"]
    )
    assert rows["PP8"]["throughput_tok_s_per_chip"] == pytest.approx(
        (4096 / int(rows["PP8"]["chips"])) / (pp8_stage * 1e-6), rel=1e-2
    )
    assert rows["TP8 x EP8"]["throughput_tok_s_per_chip"] == pytest.approx(
        (4096 / int(rows["TP8 x EP8"]["chips"])) / (tp8_stage * 1e-6), rel=1e-2
    )


def test_pp_e2e_per_op_step_us_and_gains_share_e2e_scale() -> None:
    """Verify PP>1 E2E --per-op-step-us compares and reports on E2E latency scale."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    wl = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=4096,
        chunk_size=256,
        tp=1,
        ep=1,
        pp=8,
        moe_mode="grouped_on_chip",
        moe_mode_explicit=True,
    )
    uncal = advisor.advise(profile, wl, chip)
    e2e_floor = float(uncal.metrics["step_floor_us"]["value"])
    e2e_per_op = float(uncal.metrics["per_op_step_us"]["value"])
    assert e2e_per_op >= e2e_floor
    assert float(uncal.metrics["compiler_proof_gain_us"]["value"]) >= 0.0
    # Passing E2E measured per_op faster than E2E fused achievable (~140,354 us)
    # must reject fused scopes instead of returning an 87% phantom speedup.
    fast_measured = advisor.advise(
        profile,
        dataclasses.replace(wl, per_op_step_us=115_000.0),
        chip,
    )
    assert fast_measured.recommended_scope == "per_op"
    assert float(fast_measured.metrics["fusion_gain_max"]["value"]) == 0.0


def test_ici_slice_dp_search_layer_groups_allows_grouped_scratchpad() -> None:
    """Verify ICI-slice DP allows grouped scratchpad and cross-slice DCN forbids it."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    ici_wl = advisor.WorkloadSpec(
        phase="decode",
        batch=64,
        context=4096,
        tp=16,
        dp=2,
        ep=32,
    )
    ici_unpinned = advisor.search_layer_groups(profile, ici_wl, chip)
    ici_grouped = advisor.search_layer_groups(
        profile,
        dataclasses.replace(ici_wl, moe_mode="grouped_on_chip", moe_mode_explicit=True),
        chip,
    )
    ici_masked = advisor.search_layer_groups(
        profile,
        dataclasses.replace(ici_wl, moe_mode="masked_on_chip", moe_mode_explicit=True),
        chip,
    )
    assert ici_unpinned.best is not None
    assert ici_grouped.best is not None
    assert ici_masked.best is not None
    assert ici_unpinned.best.moe_mode == "grouped_on_chip"
    assert ici_unpinned.best.max_vmem_tokens == ici_grouped.best.max_vmem_tokens
    assert ici_unpinned.best.max_vmem_tokens != ici_masked.best.max_vmem_tokens

    wl = advisor.WorkloadSpec(
        phase="decode",
        batch=640,
        context=4096,
        tp=16,
        dp=16,
        ep=256,
    )
    unpinned = advisor.search_layer_groups(profile, wl, chip)
    pinned_masked = advisor.search_layer_groups(
        profile,
        dataclasses.replace(wl, moe_mode="masked_on_chip", moe_mode_explicit=True),
        chip,
    )
    assert unpinned.best is not None
    assert pinned_masked.best is not None
    assert unpinned.best.step_bound_us == pytest.approx(
        pinned_masked.best.step_bound_us, abs=1e-2
    )
    assert unpinned.best.max_vmem_tokens == pinned_masked.best.max_vmem_tokens


def test_tight_scratchpad_budget_matches_recommended_moe_mode() -> None:
    """Verify recommended_moe_mode matches scratchpad bytes below the row tile."""
    profile = advisor.resolve_model_profile("glm-5.2")
    chip = advisor.resolve_chip_spec("tpu7x")
    wl = advisor.WorkloadSpec(
        phase="decode",
        batch=24,
        context=4096,
        tp=16,
        ep=16,
        dcp=8,
        vmem_budget_mib=11.5,
    )
    report = advisor.advise(profile, wl, chip)
    assert report.recommended_scope == "whole_step"
    assert report.recommended_moe_mode == "grouped_on_chip"
    grouped_bytes = advisor.compute_per_token_vmem_bytes(
        profile, dataclasses.replace(wl, moe_mode="grouped_on_chip")
    )["total_per_token_bytes"]
    assert report.per_token_vmem_bytes == grouped_bytes


def test_saturation_comparison_and_layout_rows_format_effective_axes() -> None:
    """Verify inactive PCP/DCP axes do not leak into saturation or comparison labels."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    report = advisor.advise(
        profile,
        advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            isl=4096,
            context=4096,
            tp=8,
            ep=8,
            pcp=2,
            objective="both",
        ),
        chip,
    )
    assert "PCP2" not in report.verdict
    assert "PCP2" not in report.rationale
    cmp_res = advisor.compare_parallelism_candidates(
        profile,
        (advisor.ParallelLayout(tp=8, ep=8, dcp=4),),
        chip=chip,
        base_workload=advisor.WorkloadSpec(phase="prefill", batch=1, isl=4096),
    )
    rows = cmp_res["candidates"]
    assert isinstance(rows, list)
    assert rows[0]["layout"] == "TP8 x EP8"


def test_non_ar_collectives_keep_provenance_assumed_and_unresolved() -> None:
    """Verify unmeasured PP/A2A/DCP hops keep collective provenance ASSUMED."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    wl = advisor.WorkloadSpec(
        phase="decode",
        batch=4,
        context=4096,
        tp=2,
        ep=2,
        pp=4,
        per_op_step_us=12_000.0,
    )
    ar_bytes = wl.batch * profile.hidden_size * 2
    meas = specs.MeasurementsData(
        source_desc="unit-ar-only",
        launch_gap_p50_us=1.2,
        launch_gap_p90_us=1.6,
        collective_calls=(
            specs.CollectiveCall(
                path="xla",
                op="all-reduce",
                group_size=2,
                bytes=ar_bytes,
                latency_us=12.0,
                n=1,
            ),
            specs.CollectiveCall(
                path="in_kernel",
                op="all-reduce",
                group_size=2,
                bytes=ar_bytes,
                latency_us=6.0,
                n=1,
            ),
        ),
    )
    report = advisor.advise(profile, wl, chip, measurements=meas)
    assert report.metrics["boundary_cost_us"]["tag"] == "ASSUMED"
    assert report.metrics["gain_assumed_us"]["tag"] == "ASSUMED"
    unresolved_names = {entry["name"] for entry in report.unresolved_assumptions}
    assert "collective_latency_us" in unresolved_names


def test_fusion_and_expected_gain_max_propagate_assumed_provenance() -> None:
    """Verify fusion_gain_max and expected_gain_max reflect ASSUMED inputs."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    report = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=4, context=4096, tp=8, ep=8, dcp=4),
        chip,
    )
    assert report.metrics["fusion_gain_max"]["tag"] == "ASSUMED"
    assert report.metrics["expected_gain_max"]["tag"] == "ASSUMED"


def test_per_op_step_us_inequality_uses_unrounded_measurement() -> None:
    """Verify measured per_op_step_us gate compares without 2-decimal round-up."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    base = advisor.WorkloadSpec(
        phase="decode", batch=4, context=4096, tp=8, ep=8, dcp=4
    )
    uncal = advisor.advise(profile, base, chip)
    ws_ach = scope_by_name(uncal, "whole_step").step_achievable_us
    # Strictly below ws_ach by 0.004 us, which rounds up to ws_ach at 2 decimals.
    slightly_faster = ws_ach - 0.004
    gated = advisor.advise(
        profile,
        dataclasses.replace(base, per_op_step_us=slightly_faster),
        chip,
    )
    assert gated.recommended_scope == "per_op"


def test_provenance_metric_meta_matches_updated_formulas() -> None:
    """Verify updated provenance formula strings for ridge, throughput, and gain."""
    meta = verdict.PROVENANCE_METRIC_META
    assert "full_weight_bytes / bw_hbm" in meta["compute_bound_at"][1]
    assert "real_step_tokens" in meta["throughput_tok_s_per_chip"][1]
    assert "stage_bound" in meta["throughput_tok_s_per_chip"][1]
    assert "per_op_ref_zero_hop_us" in meta["gain_fact_us"][1]
    assert "overlapped" in meta["gain_fact_us"][1]


def test_layer_group_search_records_and_formats_moe_mode() -> None:
    """Verify LayerGroupCandidate carries winning MoE mode and table displays it."""
    report = advisor.search_layer_groups(
        "qwen3.5-397b",
        specs.WorkloadSpec(
            phase="prefill", batch=1, isl=4096, chunk_size=2048, tp=8, ep=8
        ),
        "tpu7x",
    )
    assert report.candidates
    assert all(
        cand.moe_mode in ("masked_on_chip", "grouped_on_chip")
        for cand in report.candidates
    )
    rendered = text_format.format_layer_group_search(report)
    assert "MoE Mode" in rendered
    assert report.candidates[0].moe_mode in rendered


def test_pp_steady_state_throughput_independent_of_stage_count() -> None:
    """Verify steady-state PP throughput tracks bottleneck stage rate across pp."""
    base_profile = advisor.resolve_model_profile("qwen3.5-397b")
    divisible_pp8_profile = dataclasses.replace(
        base_profile,
        name="qwen3.5-pp8-divisible",
        num_layers=56,
        num_attention_layers=16,
        num_linear_layers=40,
        num_moe_layers=56,
    )
    chip = advisor.resolve_chip_spec("tpu7x")
    pp1 = advisor.advise(
        divisible_pp8_profile,
        specs.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=4096,
            chunk_size=4096,
            tp=8,
            pp=1,
            ep=8,
        ),
        chip,
    )
    pp8_mb1 = advisor.advise(
        divisible_pp8_profile,
        specs.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=4096,
            chunk_size=4096,
            microbatches=1,
            tp=8,
            pp=8,
            ep=8,
        ),
        chip,
    )
    pp8_mb8 = advisor.advise(
        divisible_pp8_profile,
        specs.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=4096,
            chunk_size=0,
            microbatches=8,
            tp=8,
            pp=8,
            ep=8,
        ),
        chip,
    )
    pp1_tput = float(pp1.metrics["throughput_tok_s_per_chip"]["value"])
    pp8_tput = float(pp8_mb1.metrics["throughput_tok_s_per_chip"]["value"])
    pp8_mb8_tput = float(pp8_mb8.metrics["throughput_tok_s_per_chip"]["value"])
    pp8_rec = next(s for s in pp8_mb1.scopes if s.scope == pp8_mb1.recommended_scope)
    expected_stage_tput = (4096 * chip.devices_per_chip / (8 * 8)) / (
        pp8_rec.step_bound_us * 1e-6
    )
    assert pp8_tput == pytest.approx(expected_stage_tput, rel=1e-3)
    assert pp8_mb8_tput == pytest.approx(pp8_tput, rel=1e-3)
    assert pp8_tput > 0.9 * pp1_tput


def test_prefill_context_assumption_clamped_and_per_stage_source_pp_guard() -> None:
    """Verify prefill context clamp and per-stage trace guards on PP mismatch/PP=1."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    prefill_rep = advisor.advise(
        profile,
        specs.WorkloadSpec(phase="prefill", batch=1, isl=2048, osl=1024, tp=8, ep=8),
        chip,
    )
    ctx_item = next(
        item for item in prefill_rep.unresolved_assumptions if item["name"] == "context"
    )
    assert ctx_item["band"] == [2048.0, 2048.0]

    stage_trace = specs.MeasurementsData(
        source_desc="stage-trace",
        step_unit="per_stage",
        source_pp=4,
        per_op_step_us=5000.0,
        launch_gap_p50_us=1.0,
        launch_gap_p90_us=2.0,
        launch_gap_n=4,
    )
    pp8_mismatched = advisor.advise(
        profile,
        specs.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
        chip,
        measurements=stage_trace,
    )
    assert pp8_mismatched.metrics["per_op_step_us"]["tag"] == "ASSUMED"
    assert pp8_mismatched.confidence != "validated_end_to_end"

    pp1_per_stage = advisor.advise(
        profile,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pp=1),
        chip,
        measurements=dataclasses.replace(stage_trace, source_pp=1),
    )
    assert pp1_per_stage.confidence != "validated_end_to_end"


def test_real_step_tokens_pcp_unaligned_and_saturation_objective_both() -> None:
    """Verify unpadded real_step_tokens on PCP, objective=both, and determinism."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    for isl_val in (1, 5):
        wl = specs.WorkloadSpec(
            phase="prefill", batch=1, isl=isl_val, chunk_size=0, tp=8, ep=8, pcp=4
        )
        rep = advisor.advise(profile, wl, chip)
        rec = scope_by_name(rep, rep.recommended_scope)
        expected = (float(isl_val) * chip.devices_per_chip / 32) / (
            rec.step_bound_us * 1e-6
        )
        assert float(
            rep.metrics["throughput_tok_s_per_chip"]["value"]
        ) == pytest.approx(expected, rel=1e-3)

    both_rep = advisor.advise(
        profile,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, objective="both"),
        chip,
    )
    assert both_rep.verdict in (
        "megakernel_likely",
        "fused_layer_likely",
        "stay_per_op",
    )
    layouts = [
        models.ParallelLayout(tp=8, ep=8, pp=1),
        models.ParallelLayout(tp=4, ep=8, dp=2, pp=1),
    ]
    cmp_a = advisor.compare_parallelism_candidates(profile, layouts, chip=chip)
    cmp_b = advisor.compare_parallelism_candidates(
        profile, list(reversed(layouts)), chip=chip
    )
    assert cmp_a["best_step_layout"] == cmp_b["best_step_layout"]
    assert cmp_a["best_throughput_layout"] == cmp_b["best_throughput_layout"]

    pp_lg = advisor.search_layer_groups(
        profile,
        specs.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
        chip,
    )
    expected_pp = 8
    assert any(c.num_groups == expected_pp for c in pp_lg.candidates)


def test_pcp_ring_collective_hops_and_dcp_kv_split_validation() -> None:
    """Verify PCP ring hops add collective time and mismatched dcp/kv_split fails."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    pcp_scopes = advisor.evaluate_scopes(
        profile,
        specs.WorkloadSpec(phase="prefill", batch=1, isl=2048, tp=1, ep=1, pcp=4),
        chip,
    )
    assert next(s for s in pcp_scopes if s.scope == "per_op").comm_us > 0.0
    assert next(s for s in pcp_scopes if s.scope == "whole_step").comm_us > 0.0
    with pytest.raises(errors.MegakernelConfigError, match=r"kv_split.*must match dcp"):
        advisor.advise(
            profile,
            specs.WorkloadSpec(dcp=4, kv_split=8, tp=8, ep=8),
            chip,
        )


def _assert_layout_kv_split_reconciliation() -> None:
    """Verify preset and explicit kv_split reconcile safely via with_layout."""
    presets = ("qwen3.5-397b", "kimi-k3", "glm-5.2")
    objectives: tuple[advisor.ObjectiveMode, ...] = ("throughput", "both")
    for model_name in presets:
        for obj in objectives:
            report = advisor.advise(
                model_name, specs.WorkloadSpec(objective=obj), "tpu7x"
            )
            assert not report.verdict.startswith("invalid_config(")
            assert (
                cli.main(["--model", model_name, "--objective", obj, "--json", "-"])
                == 0
            )
            assert (
                cli.main(
                    [
                        "--model",
                        model_name,
                        "--regime-sweep",
                        "--objective",
                        obj,
                        "--json",
                        "-",
                    ]
                )
                == 0
            )
            dcp_report = advisor.advise(
                model_name,
                specs.WorkloadSpec(tp=8, ep=8, dcp=4, kv_split=4, objective=obj),
                "tpu7x",
            )
            assert not dcp_report.verdict.startswith("invalid_config(")
    with pytest.raises(errors.MegakernelConfigError, match=r"kv_split.*must match dcp"):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--ep",
                "8",
                "--dcp",
                "4",
                "--kv-split",
                "8",
            ]
        )


def _assert_balanced_stage_plan_splits() -> None:
    """Verify StagePlan spreads residual layers evenly and conserves totals."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    kimi = advisor.resolve_model_profile("kimi-k3")
    chip = advisor.resolve_chip_spec("tpu7x")
    q35_pp4_expected = [4, 4, 4, 3]
    q35_pp8_expected = [2, 2, 2, 2, 2, 2, 2, 1]
    kimi_pp8_expected = [4, 3, 3, 3, 3, 3, 3, 2]
    pp_four, pp_eight = 4, 8
    assert [
        stage.attn_layers
        for stage in build_stage_plan(q35, specs.WorkloadSpec(pp=pp_four), chip).stages
    ] == q35_pp4_expected
    assert [
        stage.attn_layers
        for stage in build_stage_plan(q35, specs.WorkloadSpec(pp=pp_eight), chip).stages
    ] == q35_pp8_expected
    assert [
        stage.attn_layers
        for stage in build_stage_plan(
            kimi, specs.WorkloadSpec(pp=pp_eight), chip
        ).stages
    ] == kimi_pp8_expected
    assert _split_residual(11, [15, 15, 15]) == [4, 4, 3]
    for profile in (q35, kimi):
        expected_idx = (
            profile.num_indexer_layers if models.has_dsa_profile(profile) else 0
        )
        for pp_degree in (2, 3, 4, 5, 8):
            plan = build_stage_plan(profile, specs.WorkloadSpec(pp=pp_degree), chip)
            assert sum(stage.num_layers for stage in plan.stages) == profile.num_layers
            assert (
                sum(stage.attn_layers for stage in plan.stages)
                == profile.num_attention_layers
            )
            assert (
                sum(stage.linear_layers for stage in plan.stages)
                == profile.num_linear_layers
            )
            assert (
                sum(stage.moe_layers for stage in plan.stages) == profile.num_moe_layers
            )
            assert sum(stage.indexer_layers for stage in plan.stages) == expected_idx


def _assert_gpipe_weights_slowest_evaluated_stage() -> None:
    """Verify GPipe mb_extra weights the slowest evaluated stage per scope."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    groups = (15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 15, 15)
    wl = specs.WorkloadSpec(
        phase="prefill",
        batch=4,
        isl=256,
        chunk_size=0,
        microbatches=4,
        pp=4,
        tp=8,
        ep=8,
        op_overhead_us=10.0,
        layer_groups=groups,
    )
    eval_res = evaluate_scopes_with_context(q35, wl, chip)
    plan = build_stage_plan(q35, eval_res.eval_workload, chip)
    stage_ests: list[tuple[specs.ScopeEstimate, ...]] = []
    for stage_idx, stage in enumerate(plan.stages):
        sub_ctx = dataclasses.replace(
            _ScopeContextBuilder(
                q35,
                eval_res.eval_workload,
                chip,
                _StageEvalTarget(
                    stage_slice=stage, include_pp_handoff=stage_idx < plan.pp - 1
                ),
            ).build("", None),
            launch_gap_upper_us=eval_res.scope_context.launch_gap_upper_us,
        )
        stage_ests.append(
            tuple(evaluate_scopes_for_context(sub_ctx, q35, eval_res.eval_workload)[0])
        )
    pp_tot = evaluate_pipeline_stage_totals(
        q35,
        eval_res.eval_workload,
        chip,
        eval_res.estimates,
        (eval_res.scope_context.launch_gap_upper_us, None),
    )["layer_group"]
    lg_idx = 2
    lg_stages = [ests[lg_idx] for ests in stage_ests]
    stage0_lg, stage1_lg = lg_stages[0], lg_stages[1]
    assert stage1_lg.step_bound_us > stage0_lg.step_bound_us
    mb_extra = 3
    expected_e2e = (
        sum(est.step_bound_us - est.host_head_us for est in lg_stages)
        + mb_extra * (stage1_lg.step_bound_us - stage1_lg.host_head_us)
        + stage0_lg.host_head_us
    )
    expected_ops = sum(est.ops_per_step for est in lg_stages) + (
        mb_extra * stage1_lg.ops_per_step
    )
    assert pp_tot.e2e_bound_us == pytest.approx(expected_e2e, rel=1e-6)
    assert pp_tot.e2e_ops == expected_ops


def _assert_pp_e2e_scope_selection_and_source_scope_gate() -> None:
    """Verify pp>1 _select_scopes uses E2E totals and source_scope gate."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    wl_pp8 = specs.WorkloadSpec(
        phase="decode", batch=8, isl=2048, context=2048, tp=8, ep=8, pp=8
    )
    eval_res = evaluate_scopes_with_context(q35, wl_pp8, chip)
    pp_totals = evaluate_pipeline_stage_totals(
        q35,
        eval_res.eval_workload,
        chip,
        eval_res.estimates,
        (eval_res.scope_context.launch_gap_upper_us, None),
    )
    lg_e2e_ach = pp_totals["layer_group"].e2e_achievable_us
    gated_below = advisor.advise(
        q35,
        dataclasses.replace(wl_pp8, per_op_step_us=lg_e2e_ach - 0.004),
        chip,
    )
    assert gated_below.recommended_scope == "per_op"
    assert "layer_group skipped despite lower floor" in gated_below.rationale
    assert "measured per_op step" in gated_below.rationale

    gated_above = advisor.advise(
        q35,
        dataclasses.replace(wl_pp8, per_op_step_us=lg_e2e_ach + 0.004),
        chip,
    )
    assert gated_above.recommended_scope == "layer_group"

    ungated_pp8 = advisor.advise(q35, wl_pp8, chip)
    assert (
        f"{ungated_pp8.recommended_scope} "
        f"({pp_totals[ungated_pp8.recommended_scope].e2e_bound_us:.1f} us)"
    ) in ungated_pp8.rationale
    if "vs runner-up " in ungated_pp8.rationale:
        runner_up_clause = ungated_pp8.rationale.split("vs runner-up ", 1)[1]
        assert re.search(r"^\S+ \([^)]*, \+\d+\.\d us,", runner_up_clause)
        assert "+-" not in ungated_pp8.rationale

    whole_step_trace = specs.MeasurementsData(
        source_desc="fused-whole-step",
        source_scope="whole_step",
        step_unit="e2e",
        step_time_us=1200.0,
        launch_gap_p50_us=1.0,
        launch_gap_p90_us=2.0,
        launch_gap_n=10,
    )
    trace_rep = advisor.advise(
        q35,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        chip,
        measurements=whole_step_trace,
    )
    assert trace_rep.confidence == "bounded"
    assert trace_rep.metrics["per_op_step_us"]["tag"] == "ASSUMED"


def _assert_vmem_monotonic_masked_moe() -> None:
    """Verify masked_on_chip padding and step_bound_us decrease smoothly."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    chip = advisor.resolve_chip_spec("tpu7x")
    budgets = (8.0, 12.0, 16.0, 18.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0, 56.0)
    base = specs.WorkloadSpec(
        phase="decode",
        batch=512,
        tp=8,
        ep=8,
        segment_layers=4,
        moe_mode="masked_on_chip",
        moe_mode_explicit=True,
    )
    by_scope: dict[specs.FusionScope, list[specs.ScopeEstimate]] = {
        scope: [] for scope in ALL_SCOPES
    }
    for budget_mib in budgets:
        scopes = advisor.evaluate_scopes(
            q35, dataclasses.replace(base, vmem_budget_mib=budget_mib), chip
        )
        for est in scopes:
            if est.feasible:
                by_scope[est.scope].append(est)
    tol = 1e-9
    for scope in ALL_SCOPES:
        feasible_series = by_scope[scope]
        if not feasible_series:
            continue
        for prev, curr in itertools.pairwise(feasible_series):
            assert curr.moe_flop_factor <= prev.moe_flop_factor + tol
            assert curr.step_bound_us <= prev.step_bound_us + tol


def _assert_canonical_sharding_helpers() -> None:
    """Verify tp=1+dcp shorthand, inactive pcp in decode, and mixed rejection."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    kimi = advisor.resolve_model_profile("kimi-k3")
    chip = advisor.resolve_chip_spec("tpu7x")
    expected_tp_eight = 8
    expected_dcp_eight = 8
    expected_ep_kimi = 128
    dp_thirty_two = 32
    assert (
        specs.default_ep_degree(kimi, expected_tp_eight, dp_thirty_two, 1)
        == expected_ep_kimi
    )
    rec = advisor.recommend_parallelism(
        q35,
        chip,
        options=advisor.ParallelismSearchOptions(phase="decode", tp=1, ep=8, dcp=8),
    )
    eff_tp = vmem.effective_tp(
        specs.WorkloadSpec(phase="decode", tp=rec.tp, dcp=rec.dcp, pcp=rec.pcp)
    )
    assert eff_tp == expected_tp_eight
    assert rec.dcp == expected_dcp_eight
    assert rec.ep == expected_tp_eight
    ref_advise = advisor.advise(
        q35, specs.WorkloadSpec(phase="decode", batch=16, tp=1, ep=8, dcp=8), chip
    )
    assert rec.hbm_used_gb == ref_advise.hbm_used_gb

    expected_dcp_four = 4
    eval_target = _EvalTarget(q35, chip)
    sel = _select_layouts_for_target(
        eval_target,
        specs.WorkloadSpec(phase="decode"),
        advisor.ParallelismSearchOptions(phase="decode", tp=1, dcp=4, pcp=2),
        None,
    )
    assert sel.decode.tp == expected_dcp_four
    assert sel.decode.dcp == expected_dcp_four
    sel_pcp1 = _select_layouts_for_target(
        eval_target,
        specs.WorkloadSpec(phase="decode"),
        advisor.ParallelismSearchOptions(phase="decode", tp=1, dcp=4, pcp=1),
        None,
    )
    assert sel_pcp1.decode.tp == expected_dcp_four
    sel_tp8 = _select_layouts_for_target(
        eval_target,
        specs.WorkloadSpec(phase="decode"),
        advisor.ParallelismSearchOptions(phase="decode", tp=8, dcp=4, pcp=2),
        None,
    )
    assert sel_tp8.decode.tp == expected_tp_eight
    assert sel_tp8.decode.dcp == expected_dcp_four

    with pytest.raises(errors.MegakernelConfigError, match=r"tp=1 shorthand.*pcp > 1"):
        advisor.advise_regimes(
            q35,
            chip,
            options=advisor.RegimeSweepOptions(tp=1, ep=8, dcp=8, pcp=2),
        )

    with pytest.raises(
        errors.MegakernelConfigError, match=r"tp=1 shorthand.*invalid when pcp > 1"
    ):
        advisor.recommend_parallelism(
            q35,
            chip,
            options=advisor.ParallelismSearchOptions(phase="mixed", tp=1, dcp=4, pcp=2),
        )
    with pytest.raises(
        errors.MegakernelConfigError, match=r"tp=1 shorthand.*invalid when pcp > 1"
    ):
        _select_layouts_for_target(
            eval_target,
            specs.WorkloadSpec(phase="mixed"),
            advisor.ParallelismSearchOptions(phase="mixed", tp=1, dcp=4, pcp=2),
            None,
        )


def _assert_cli_explicit_zero_and_exempt_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit disallowed zero flags fail while exempt step passes."""
    bad_argvs = (
        ["--model", "qwen3.5-397b", "--regime-sweep", "--osl", "0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--context", "0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--prefix-hit-rate", "0.0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--spec-tokens", "0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--chunk-size", "0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--microbatches", "0"],
        ["--model", "qwen3.5-397b", "--regime-sweep", "--segment-layers", "0"],
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--phase",
            "decode",
            "--spec-tokens",
            "0",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--phase",
            "prefill",
            "--max-rows-per-call",
            "0",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--search-layer-groups",
            "--segment-layers",
            "0",
        ],
    )
    for argv in bad_argvs:
        with pytest.raises(
            errors.MegakernelConfigError, match=r"cannot be combined|not valid"
        ):
            cli.main(argv)

    synthetic_flags: dict[str, object] = {
        flag[2:].replace("-", "_"): None
        for flag in cli.FLAG_APPLICABILITY_TABLE["regime_sweep"]
    }
    synthetic_flags["osl"] = 0
    synthetic_flags["prefix_hit_rate"] = 0.0
    bad_synthetic = _disallowed_flags_for_mode("regime_sweep", synthetic_flags)
    assert "--osl" in bad_synthetic
    assert "--prefix-hit-rate" in bad_synthetic

    monkeypatch.setattr(sys, "argv", ["advisor", *bad_argvs[0]])
    assert _run_cli_entrypoint() == constants.INVALID_CONFIG_EXIT_CODE

    assert (
        cli.main(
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
        == 0
    )


def test_core_layout_pipeline_vmem_and_cli_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify core layout, pipeline, VMEM monotonicity, and CLI invariants."""
    _assert_layout_kv_split_reconciliation()
    _assert_balanced_stage_plan_splits()
    _assert_gpipe_weights_slowest_evaluated_stage()
    _assert_pp_e2e_scope_selection_and_source_scope_gate()
    _assert_vmem_monotonic_masked_moe()
    _assert_canonical_sharding_helpers()
    _assert_cli_explicit_zero_and_exempt_defaults(monkeypatch)


def test_microbatched_pp_stages_sum_per_stage_not_slowest() -> None:
    """Verify PP>1 microbatched E2E totals price each stage slice independently."""
    q35, chip = advisor.resolve_model_profile("qwen3.5-397b"), make_chip()
    rows, n_calls = 16, 4
    wl = specs.WorkloadSpec(
        phase="decode",
        batch=rows * n_calls,
        isl=2048,
        context=4096,
        tp=1,
        ep=1,
        pp=8,
        max_rows_per_call=rows,
    )
    ev = evaluate_scopes_with_context(q35, wl, chip)
    ewl, plan = ev.eval_workload, build_stage_plan(q35, ev.eval_workload, chip)
    swl = dataclasses.replace(
        ewl, batch=rows, max_rows_per_call=0, host_head_fused_us=0.0
    )
    gap = ev.scope_context.launch_gap_upper_us
    lgs: list[advisor.ScopeEstimate] = []
    for i, st in enumerate(plan.stages):
        ctx = dataclasses.replace(
            _ScopeContextBuilder(
                q35,
                swl,
                chip,
                _StageEvalTarget(stage_slice=st, include_pp_handoff=i < plan.pp - 1),
            ).build("", None),
            launch_gap_upper_us=gap,
        )
        lgs.append(
            scope_by_name(
                tuple(evaluate_scopes_for_context(ctx, q35, swl)[0]), "layer_group"
            )
        )
    slow_lg = scope_by_name(ev.estimates, "layer_group")
    exp_e2e = (
        sum(n_calls * (e.step_bound_us - e.host_head_us) for e in lgs)
        + slow_lg.host_head_us
    )
    pp_tot = evaluate_pipeline_stage_totals(q35, ewl, chip, ev.estimates, (gap, None))[
        "layer_group"
    ]
    slow_only = (
        plan.pp * (slow_lg.step_bound_us - slow_lg.host_head_us) + slow_lg.host_head_us
    )
    assert exp_e2e < slow_only
    assert pp_tot.e2e_bound_us == pytest.approx(exp_e2e, rel=1e-6)


def test_vmem_validation_direct_and_scope_infeasibility_reasons() -> None:
    """Verify layer-family validation, recurrent bytes, adaptive ring, and reasons."""
    fam_ws = scope_by_name(
        advisor.advise(
            make_profile(layer_families=("unknown_family",)),
            make_workload(tp=1, ep=1),
            "tpu7x",
        ),
        "whole_step",
    )
    assert fam_ws.support == "outside_core_limits"
    assert "family_not_in_core" in fam_ws.blockers
    reasons, hard = vmem.collect_validation_reasons(
        make_profile(), make_workload(tp=3, ep=1)
    )
    assert hard
    assert reasons
    with pytest.raises(errors.MegakernelConfigError):
        vmem.validate_advise_inputs(make_profile(), make_workload(tp=3, ep=1))

    lin = dataclasses.replace(
        make_profile(num_layers=4, layer_families=("linear",)),
        linear_value_heads=8,
        linear_key_heads=4,
        linear_key_dim=64,
        linear_value_dim=64,
        linear_conv_kernel=4,
        num_linear_layers=4,
    )
    exp_rec = ((4 * 64) * 64 + (2 * 2 * 64 + 4 * 64) * 4) * 2.0
    assert roofline.recurrent_state_bytes_per_layer_req(
        lin, 4, 2, 2.0
    ) == pytest.approx(exp_rec)
    q35, chip = advisor.resolve_model_profile("qwen3.5-397b"), make_chip()
    grp_wl = specs.WorkloadSpec(
        phase="decode",
        batch=16,
        batch_explicit=True,
        tp=8,
        ep=8,
        pp=2,
        moe_mode="grouped_in_hbm",
        moe_mode_explicit=True,
    )
    gws = scope_by_name(advisor.advise(q35, grp_wl, "tpu7x"), "whole_step")
    assert not gws.feasible
    assert gws.reason.endswith("; moe_call_boundary")
    assert gws.reason != "moe_call_boundary"

    bwl = dataclasses.replace(make_workload(tp=8, ep=8, batch=16), vmem_budget_mib=30.0)
    ctx = _ScopeContextBuilder(q35, bwl, chip).build()
    wide, mid, narrow = (
        select_adaptive_ring(ctx, bwl, 0, ring_tokens=16),
        select_adaptive_ring(ctx, bwl, 0, ring_tokens=64),
        select_adaptive_ring(ctx, bwl, 0, ring_tokens=128),
    )
    assert (wide.dense_slots, wide.expert_slots) == (9, 10)
    assert (mid.dense_slots, mid.expert_slots) == (7, 8)
    assert (narrow.dense_slots, narrow.expert_slots) == (5, 4)
    assert wide.dense_slots > mid.dense_slots > narrow.dense_slots
    assert wide.expert_slots > mid.expert_slots > narrow.expert_slots

    for split_batch, exp_slots in ((512, (8, 8)), (1024, (5, 4))):
        swl = make_workload(tp=8, ep=8, batch=split_batch, context=4096)
        sctx = _ScopeContextBuilder(q35, swl, chip).build()
        sbud = vmem.scope_vmem_and_ops("whole_step", sctx, q35, swl)
        assert sbud.feasible and sctx.active_tokens > sbud.max_vmem_tokens
        assert (sbud.selected_dense_slots, sbud.selected_expert_slots) == exp_slots


def test_verdict_oom_confidence_rationale_and_comparison_guards() -> None:
    """Verify HBM OOM verdict, rationale gating, trace calibration, and step_unit."""
    q35, adv = advisor.resolve_model_profile("qwen3.5-397b"), advisor.advise
    oom = adv(q35, specs.WorkloadSpec(phase="decode", batch=1, tp=1, ep=1), "v6e")
    assert (oom.hbm_fits, oom.verdict) == (False, "hbm_oom")

    dense = make_profile(
        hidden_size=4096,
        intermediate_size=14336,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=32,
    )
    hbm_wl = dataclasses.replace(
        make_workload(phase="decode", batch=512, context=4096, tp=16, ep=16),
        vmem_budget_mib=30.0,
    )
    hbm_rep = adv(dense, hbm_wl, "tpu7x")
    assert hbm_rep.hbm_fits is True
    assert not hbm_rep.verdict.startswith("invalid_config")
    assert hbm_rep.recommended_scope == "per_op"
    assert hbm_rep.active_tokens >= hbm_rep.ridge_tokens
    assert hbm_rep.binding_unit == "hbm"
    assert "compute-bound" not in hbm_rep.rationale

    empty_tr = specs.MeasurementsData(
        source_desc="empty-trace",
        source_kind="xprof_trace",
        source_chip="tpu7x",
        source_phase="decode",
        source_tp=8,
        source_ep=8,
    )
    assert is_calibrated_trace(empty_tr) is False
    pp1_tr = dataclasses.replace(
        empty_tr,
        source_desc="pp1-per-stage",
        source_pp=1,
        step_unit="per_stage",
        per_op_step_us=100.0,
    )
    wl1 = specs.WorkloadSpec(phase="decode", tp=8, ep=8, pp=1, batch=16)
    assert "step_unit" in workload_dim_mismatches(
        pp1_tr, wl1, require_source_dims=False
    )
    pp2_rep = adv(
        q35,
        specs.WorkloadSpec(phase="decode", tp=8, ep=8, pp=2, batch=16),
        "tpu7x",
        measurements=dataclasses.replace(pp1_tr, source_pp=2, source_batch=16),
    )
    assert pp2_rep.metrics["per_op_step_us"]["tag"] == "DERIVED"
    assert pp2_rep.confidence == "bounded"


def test_op_overhead_zero_is_continuous_not_sentinel() -> None:
    """Verify explicit op_overhead_us=0.0 is continuous while None inherits priors."""
    qwen, adv, cont_tol = (
        advisor.resolve_model_profile("qwen3.5-397b"),
        advisor.advise,
        0.25,
    )
    for regime in get_args(specs.DispatchRegime):
        bkw = {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "dispatch_regime": regime,
        }
        po0 = scope_by_name(
            adv(qwen, make_workload(**bkw, op_overhead_us=0.0), "tpu7x"), "per_op"
        )
        assert po0.launch_us == 0.0
        if regime == "zero_floor":
            with pytest.raises(errors.MegakernelConfigError, match="zero_floor"):
                adv(qwen, make_workload(**bkw, op_overhead_us=0.001), "tpu7x")
            continue
        po_e = scope_by_name(
            adv(qwen, make_workload(**bkw, op_overhead_us=0.001), "tpu7x"), "per_op"
        )
        assert abs(po0.step_bound_us - po_e.step_bound_us) < cont_tol

    assert specs.WorkloadSpec().op_overhead_us is None
    wl_c = make_workload(
        phase="decode", batch=16, tp=8, ep=8, dispatch_regime="compiled_xla"
    )
    po_c = scope_by_name(adv(qwen, wl_c, "tpu7x"), "per_op")
    assert po_c.launch_us == pytest.approx(
        po_c.ops_per_step * constants.COMPILED_XLA_GAP_P50_US
    )


def test_per_op_vmem_overflow_never_returns_separate_likely() -> None:
    """Verify tiny VMEM failing per_op returns vmem_oom, never separate_likely."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    wl = dataclasses.replace(
        make_workload(phase="decode", batch=16, tp=8, ep=8), vmem_budget_mib=2.0
    )
    rep = advisor.advise(qwen, wl, "tpu7x")
    assert (rep.hbm_fits, scope_by_name(rep, "per_op").feasible, rep.verdict) == (
        True,
        False,
        "vmem_oom",
    )


def test_compare_layouts_mixed_invalid_and_oom_verdict() -> None:
    """Verify compare_layouts returns no_valid_feasible_layout on invalid + OOM."""
    comp = advisor.compare_parallelism_candidates(
        "qwen3.5-397b",
        [models.ParallelLayout(tp=64, ep=64), models.ParallelLayout(tp=1, ep=1)],
        chip="tpu7x",
    )
    assert comp["verdict"] == "no_valid_feasible_layout"


def test_pp_priors_forwarding_vmem_oom_rationale_and_dcp_pow2() -> None:
    """Verify PP priors forwarding, bracket override, vmem_oom message, and dcp pow2."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    tpu7x = advisor.resolve_chip_spec("tpu7x")

    pp_wl = make_workload(phase="decode", batch=16, tp=8, ep=8, pp=2)
    custom_priors = specs.CostModelPriors(
        default_launch_gap_upper_us=25.0,
        collective_latency_us_bracket=(2.0, 9.0),
    )
    rep = advisor.advise(qwen, pp_wl, tpu7x, priors=custom_priors)
    ev = evaluate_scopes_with_context(
        qwen, pp_wl, tpu7x, options=ScopeEvalOptions(priors=custom_priors)
    )
    pp_tot = evaluate_pipeline_stage_totals(
        qwen,
        ev.eval_workload,
        tpu7x,
        ev.estimates,
        (ev.scope_context.launch_gap_upper_us, None),
        priors=custom_priors,
    )
    got_upper = float(str(rep.metrics["step_floor_us"]["band"][1]))
    assert got_upper == pytest.approx(
        pp_tot[rep.recommended_scope].e2e_upper_us, abs=0.1
    )

    voom = advisor.advise(
        qwen,
        dataclasses.replace(
            make_workload(phase="decode", batch=16, tp=8, ep=8), vmem_budget_mib=2.0
        ),
        tpu7x,
    )
    assert voom.verdict == "vmem_oom"
    assert "vmem" in voom.rationale.lower()

    reasons, hard = vmem.collect_validation_reasons(
        qwen,
        make_workload(phase="prefill", batch=1, isl=1024, tp=8, ep=8, dcp=3),
        tpu7x,
    )
    assert hard
    assert "dcp_not_power_of_two" in reasons


def test_vmem_budget_above_core_fit_emits_warning_and_v6e_headroom() -> None:
    """Verify v6e 14 MiB headroom, override warning flag, and extreme field caps."""
    v6e_spec = advisor.resolve_chip_spec("v6e")
    tpu7x_spec = advisor.resolve_chip_spec("tpu7x")
    mib_bytes = 1 << 20
    expected_v6e_headroom = 14 * mib_bytes
    expected_v6e_fit_mib = 112.0
    expected_tpu7x_fit_mib = 56.0
    assert v6e_spec.vmem_fit_headroom_bytes == expected_v6e_headroom
    assert vmem.fit_vmem_budget_bytes(chip_spec=v6e_spec) / mib_bytes == pytest.approx(
        expected_v6e_fit_mib
    )
    assert constants.DEFAULT_SOURCES_PUBLIC["vmem_fit_headroom_bytes"].startswith(
        "DERIVED:"
    )
    assert "tpu7x" in constants.DEFAULT_SOURCES_PUBLIC["vmem_fit_headroom_bytes"]
    assert vmem.fit_vmem_budget_bytes(
        tiles=Tiles(vmem_mib=62), chip_spec=tpu7x_spec
    ) / mib_bytes == pytest.approx(expected_tpu7x_fit_mib)

    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    for chip_spec, safe_mib, high_mib in (
        (tpu7x_spec, expected_tpu7x_fit_mib, 58.0),
        (v6e_spec, expected_v6e_fit_mib, 120.0),
    ):
        rep_default = advisor.advise(
            qwen, advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8), chip_spec
        )
        assert "vmem_budget_above_core_fit" not in rep_default.flags
        rep_low = advisor.advise(
            qwen,
            advisor.WorkloadSpec(
                phase="decode", batch=16, tp=8, ep=8, vmem_budget_mib=12.0
            ),
            chip_spec,
        )
        assert "vmem_budget_above_core_fit" not in rep_low.flags
        rep_exact = advisor.advise(
            qwen,
            advisor.WorkloadSpec(
                phase="decode", batch=16, tp=8, ep=8, vmem_budget_mib=safe_mib
            ),
            chip_spec,
        )
        assert "vmem_budget_above_core_fit" not in rep_exact.flags
        rep_high = advisor.advise(
            qwen,
            advisor.WorkloadSpec(
                phase="decode", batch=16, tp=8, ep=8, vmem_budget_mib=high_mib
            ),
            chip_spec,
        )
        assert "vmem_budget_above_core_fit" in rep_high.flags

    tiles_fit_7x = advisor.advise(
        qwen,
        advisor.WorkloadSpec(
            phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=62)
        ),
        tpu7x_spec,
    )
    assert tiles_fit_7x.vmem_budget_mib == pytest.approx(expected_tpu7x_fit_mib)
    assert "vmem_budget_above_core_fit" not in tiles_fit_7x.flags

    tiles_above_v6e = advisor.advise(
        qwen,
        advisor.WorkloadSpec(
            phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=126)
        ),
        v6e_spec,
    )
    assert tiles_above_v6e.vmem_budget_mib == pytest.approx(120.0)
    assert "vmem_budget_above_core_fit" in tiles_above_v6e.flags

    huge_int = 10**400
    huge_slot_bytes = 1 << 60
    huge_float = 1e308
    for bad_wl_kw in (
        {"batch": huge_int},
        {"isl": huge_int},
        {"osl": huge_int},
        {"context": huge_int},
        {"chunk_size": huge_int},
        {"spec_tokens": huge_int},
        {"max_rows_per_call": huge_int},
        {"op_overhead_us": huge_float},
        {"host_head_per_op_us": huge_float},
        {"host_head_fused_us": huge_float},
        {"per_op_step_us": huge_float},
    ):
        with pytest.raises(errors.MegakernelConfigError):
            specs.WorkloadSpec(**cast("dict[str, object]", bad_wl_kw))
    for bad_ring_kw in (
        {"dense_slots": huge_int},
        {"expert_slots": huge_int},
        {"dense_slot_bytes": huge_slot_bytes},
        {"expert_slot_bytes": huge_slot_bytes},
    ):
        with pytest.raises(errors.MegakernelConfigError):
            specs.RingPlan(**cast("dict[str, int]", bad_ring_kw))


def test_tiles_vmem_exceeding_chip_usable_rejected() -> None:
    """Verify Tiles.vmem_mib above chip usable VMEM raises MegakernelConfigError."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    tpu7x_spec = advisor.resolve_chip_spec("tpu7x")
    v6e_spec = advisor.resolve_chip_spec("v6e")

    oversized_wl = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=200)
    )
    reasons, hard = vmem.collect_validation_reasons(qwen, oversized_wl, tpu7x_spec)
    assert hard is True
    assert "tiles_vmem_exceeds_chip" in reasons
    with pytest.raises(errors.MegakernelConfigError, match=r"tiles\.vmem_mib"):
        advisor.advise(qwen, oversized_wl, tpu7x_spec)

    # Exact usable ceiling on each chip remains valid.
    ok_7x = advisor.advise(
        qwen,
        advisor.WorkloadSpec(
            phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=62)
        ),
        tpu7x_spec,
    )
    assert ok_7x.vmem_budget_mib == pytest.approx(56.0)
    ok_v6e = advisor.advise(
        qwen,
        advisor.WorkloadSpec(
            phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=126)
        ),
        v6e_spec,
    )
    assert ok_v6e.vmem_budget_mib == pytest.approx(120.0)


@pytest.mark.parametrize(
    ("chip_name", "over_mib"),
    [("tpu7x", 63), ("v6e", 127)],
)
def test_vmem_tiles_usable_plus_one_rejected(chip_name: str, over_mib: int) -> None:
    """Verify Tiles.vmem_mib at usable_mib + 1 is rejected per chip."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec(chip_name)
    usable_mib = chip_spec.vmem_usable_bytes // (1 << 20)
    assert over_mib == usable_mib + 1
    wl = advisor.WorkloadSpec(
        phase="decode", batch=16, tp=8, ep=8, tiles=Tiles(vmem_mib=over_mib)
    )
    reasons, hard = vmem.collect_validation_reasons(qwen, wl, chip_spec)
    assert hard is True
    assert "tiles_vmem_exceeds_chip" in reasons
    with pytest.raises(errors.MegakernelConfigError, match=r"tiles\.vmem_mib"):
        advisor.advise(qwen, wl, chip_spec)


def test_per_op_step_us_caller_override_never_promotes_validated_e2e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify caller per_op_step_us never promotes confidence via source text."""
    qwen = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    cal_launch_only = advisor.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xprof_trace", "file": "cal.xplane.pb"},
            "launch_gap_us": {"p50": 1.5, "p90": 2.0, "n": 10},
        },
        chip_name="tpu7x",
    )
    orig_resolve = verdict._resolve_per_op_baseline

    def _renamed_source(
        inputs: object, pp_totals: object
    ) -> verdict._ResolvedPerOpBaseline:
        """Return caller per_op baseline with non-standard source label."""
        res = orig_resolve(
            cast("verdict._EvalInputs", inputs),
            cast(
                "Mapping[advisor.FusionScope, verdict._PPStageTotals] | None", pp_totals
            ),
        )
        return dataclasses.replace(res, source="reworded-source-text")

    monkeypatch.setattr(verdict, "_resolve_per_op_baseline", _renamed_source)
    caller_per_op_us = 250.0
    rep = advisor.advise(
        qwen,
        advisor.WorkloadSpec(
            phase="decode", batch=16, tp=8, ep=8, per_op_step_us=caller_per_op_us
        ),
        chip_spec,
        measurements=cal_launch_only,
    )
    assert rep.confidence == "bounded"


def test_all_nine_locked_hf_snapshots_parse_and_validate_invariants() -> None:
    """Verify all 9 locked HF snapshots against preset parity and rejection guards."""
    snaps = load_all_hf_snapshots()
    extras = {
        "kimi-k3.1-pro": (93, 69, 24, 7168, 896, "bf16", "mxfp4", "fp32", True),
        "qwen3.8-2.4t": (92, 69, 23, 8192, 512, "bf16", "bf16", "bf16", False),
    }
    assert set(snaps) == set(models.MODEL_PRESETS) | {"deepseek-v3", *extras}
    for slug in sorted(models.MODEL_PRESETS):
        preset = models.MODEL_PRESETS[slug]
        res = models.model_profile_from_hf_config(snaps[slug]["config"])
        assert dataclasses.replace(res, dtype_source=preset.dtype_source) == preset
    dsv3 = snaps["deepseek-v3"]["config"]
    for fn in (models.parse_hf_config_profile, models.model_profile_from_hf_config):
        with pytest.raises(models.UnsupportedArchitectureError, match="deepseek_v3"):
            fn(dsv3)
    fields = ("num_layers", "num_linear_layers", "num_attention_layers", "hidden_size")
    dt_fields = ("num_experts", "weight_dtype", "expert_dtype", "state_dtype")
    for slug, exp in extras.items():
        parsed = models.parse_hf_config_profile(snaps[slug]["config"], name=slug)
        got = (
            *(getattr(parsed, k) for k in fields + dt_fields),
            models.has_dsa_profile(parsed),
        )
        assert got == exp
        with pytest.raises(models.UnsupportedArchitectureError):
            models.model_profile_from_hf_config(snaps[slug]["config"])
