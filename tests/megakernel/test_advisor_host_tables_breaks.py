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
"""Physics, legality, parser, and CLI tests for host tables and fusion breaks."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_HANDOFF_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_engram_host_table,
    build_host_table_profile,
    build_preset_workload,
    build_tp_flip_profiles,
    compute_decoder_param_count,
    make_chip,
    make_hf_config,
    make_profile,
    make_sparse_spec,
    make_workload,
    register_synthetic_config,
    scope_map,
    write_single_preset_json,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    chips,
    cli,
    constants,
    models,
    roofline,
    specs,
    text_format,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.models import (
    _is_prime,
    _model_dtype_elem_bytes,
)
from vllm_torchtpu.megakernel.advisor.regimes import (
    _build_disagg_handoff,
    _EvalTarget,
    _select_layouts_for_target,
)
from vllm_torchtpu.megakernel.advisor.roofline import (
    _microbatch_split_requests,
    _ScopeContextBuilder,
    _stage_per_op_io_rank,
    _StageEvalTarget,
    evaluate_scopes_for_context,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from pathlib import Path


class PresetDecodeBaseline(NamedTuple):
    """Per-scope decode baseline snapshot fields for one shipped preset."""

    step_bound_us: float
    step_floor_strict_us: float
    step_achievable_us: float
    hbm_used_gb: float
    max_vmem_tokens: int
    num_vmem_splits: int


THREE_PRESET_DECODE_BASELINES: MappingProxyType[
    str, MappingProxyType[str, PresetDecodeBaseline]
] = MappingProxyType(
    {
        "qwen3.5-397b": MappingProxyType(
            {
                "per_op": PresetDecodeBaseline(
                    4738.01, 1275.24, 8100.37, 49.884, 3328, 1
                ),
                "single_layer": PresetDecodeBaseline(
                    4725.26, 1262.49, 7322.38, 49.884, 414, 1
                ),
                "layer_group": PresetDecodeBaseline(
                    4271.88, 798.88, 6582.73, 49.884, 414, 1
                ),
                "whole_step": PresetDecodeBaseline(
                    4271.88, 798.88, 6582.73, 49.884, 414, 1
                ),
            }
        ),
        "kimi-k3": MappingProxyType(
            {
                "per_op": PresetDecodeBaseline(
                    8233.12, 5058.56, 15138.48, 55.136, 1901, 1
                ),
                "single_layer": PresetDecodeBaseline(
                    8198.53, 5023.97, 13221.39, 55.136, 290, 1
                ),
                "layer_group": PresetDecodeBaseline(
                    5809.1, 3185.62, 9752.31, 55.136, 290, 1
                ),
                "whole_step": PresetDecodeBaseline(
                    5809.1, 3185.62, 9752.31, 55.136, 290, 1
                ),
            }
        ),
        "glm-5.2": MappingProxyType(
            {
                "per_op": PresetDecodeBaseline(
                    7420.18, 2537.66, 11038.63, 48.394, 2218, 1
                ),
                "single_layer": PresetDecodeBaseline(
                    7284.37, 2401.85, 9914.31, 48.394, 295, 1
                ),
                "layer_group": PresetDecodeBaseline(
                    7122.54, 2051.8, 9550.77, 48.394, 295, 1
                ),
                "whole_step": PresetDecodeBaseline(
                    7122.54, 2051.8, 9550.77, 48.394, 295, 1
                ),
            }
        ),
    }
)

US_TOL2 = 2.0 * ROUND_HALF_UNIT_US
GB_TOL = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
WT_TOL2 = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
BYTES_PER_MB = 1_000_000.0


def _json_scope_map(report_mapping: dict[str, object]) -> dict[str, dict[str, object]]:
    """Index serialized scope dictionaries in a CLI JSON report by scope name."""
    raw_scopes = specs.as_sequence(report_mapping.get("scopes"))
    assert raw_scopes is not None
    indexed: dict[str, dict[str, object]] = {}
    for entry in raw_scopes:
        scope_dict = specs.as_mapping(entry)
        assert scope_dict is not None
        indexed[str(scope_dict["scope"])] = dict(scope_dict)
    return indexed


def _register_preset_override(
    monkeypatch: pytest.MonkeyPatch,
    profile: models.ModelProfile,
    layout: models.DeploymentPreset,
) -> None:
    """Register synthetic `profile` and `layout` into immutable module registries."""
    monkeypatch.setattr(
        models,
        "MODEL_PRESETS",
        MappingProxyType({**models.MODEL_PRESETS, profile.name: profile}),
    )
    monkeypatch.setattr(
        models,
        "REGISTERED_MODEL_ALIASES",
        MappingProxyType(
            {**models.REGISTERED_MODEL_ALIASES, profile.name: profile.name}
        ),
    )
    presets = MappingProxyType({**models.DEPLOYMENT_PRESETS, profile.name: layout})
    monkeypatch.setattr(models, "DEPLOYMENT_PRESETS", presets)


@pytest.mark.parametrize("model_slug", tuple(THREE_PRESET_DECODE_BASELINES))
def test_three_base_presets_decode_pricing_matches_baseline(model_slug: str) -> None:
    """Guard against unintended decode pricing drift across three shipped presets."""
    scope_baselines = THREE_PRESET_DECODE_BASELINES[model_slug]
    wl = specs.WorkloadSpec(phase="decode", batch=16).with_layout(
        models.DEPLOYMENT_PRESETS[model_slug].decode
    )
    report = advisor.advise(model_slug, wl, "tpu7x")
    for est in report.scopes:
        base = scope_baselines[est.scope]
        assert est.step_bound_us == pytest.approx(base.step_bound_us, abs=US_TOL2)
        assert est.step_floor_strict_us == pytest.approx(
            base.step_floor_strict_us, abs=US_TOL2
        )
        assert est.step_achievable_us == pytest.approx(
            base.step_achievable_us, abs=US_TOL2
        )
        assert report.hbm_used_gb == pytest.approx(base.hbm_used_gb, abs=GB_TOL)
        assert est.max_vmem_tokens == base.max_vmem_tokens
        assert est.num_vmem_splits == base.num_vmem_splits


# Fusion breaks, overrides, PP stage cuts, segment_layers, and search.


def test_fusion_breaks_and_override_precedence() -> None:
    """Verify host-table/CED fusion breaks, whole-step reasons, and with_layout."""
    engram_l1 = build_engram_host_table()
    engram_l14 = build_engram_host_table(
        name="engram_l14", layers=(14,), table_bytes_total=101_380_404_048
    )
    profile = build_host_table_profile(
        "break-test",
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
        host_tables=(engram_l1, engram_l14),
    )
    tpu7x = make_chip()
    dec_wl = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    assert hash(dec_wl) == hash(
        make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    )
    breaks = vmem.active_fusion_break_layers(profile, dec_wl)
    assert breaks == (1, 14)
    assert vmem.fusion_break_layer_groups(40, breaks) == (1, 13, 26)
    assert vmem.fusion_break_layer_groups(40, ()) == ()
    assert not vmem.layer_groups_cross_fusion_breaks((), (1,))

    rep = advisor.advise(profile, dec_wl, tpu7x)
    dec_sc = scope_map(rep.scopes)
    assert not dec_sc["whole_step"].feasible
    assert (
        dec_sc["whole_step"].reason
        == "Whole-step fusion bounded by host-table break (layers=[1,14])"
    )
    assert dec_sc["whole_step"].support == "outside_core_limits"
    assert "fusion_break" in dec_sc["whole_step"].blockers
    exp_lg_ops = 3
    assert dec_sc["layer_group"].feasible
    assert dec_sc["layer_group"].ops_per_step == exp_lg_ops

    err_rep = advisor.advise(
        profile, dec_wl, tpu7x, plan_error="custom_planner_failure"
    )
    err_ws = scope_map(err_rep.scopes)["whole_step"]
    assert err_ws.reason == (
        "Whole-step fusion bounded by custom_planner_failure, "
        "host-table break (layers=[1,14])"
    )
    assert {"fusion_break", "planner_rejected"} <= set(err_ws.blockers)

    hbm_wl = replace(
        dec_wl, host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True))
    )
    assert vmem.active_fusion_break_layers(profile, hbm_wl) == ()
    hbm_rep = advisor.advise(profile, hbm_wl, tpu7x)
    added_gb = (
        (engram_l1.table_bytes_total + engram_l14.table_bytes_total) / 8 / BYTES_PER_GB
    )
    assert hbm_rep.hbm_used_gb - rep.hbm_used_gb == pytest.approx(added_gb, abs=GB_TOL)
    assert scope_map(hbm_rep.scopes)["whole_step"].feasible
    assert "fusion_break" not in scope_map(hbm_rep.scopes)["whole_step"].blockers

    pf_full = make_workload(
        "prefill",
        execution="full",
        batch=8,
        isl=4096,
        tp=1,
        dp=8,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    pf_ced = replace(pf_full, execution="ced")
    assert vmem.active_fusion_break_layers(profile, pf_ced) == (20,)
    assert vmem.fusion_break_layer_groups(40, (20,)) == (20, 20)
    full_rep, ced_rep = (
        advisor.advise(profile, pf_full, tpu7x),
        advisor.advise(profile, pf_ced, tpu7x),
    )
    assert not scope_map(ced_rep.scopes)["whole_step"].feasible
    assert (
        scope_map(ced_rep.scopes)["per_op"].compute_us
        < scope_map(full_rep.scopes)["per_op"].compute_us
    )


def test_layout_override_precedence() -> None:
    """Verify layout override sorting, with_layout, & sweep override pairs."""
    unsorted_lay = models.ParallelLayout(
        tp=8,
        ep=1,
        dp=1,
        pp=1,
        dcp=1,
        pcp=1,
        host_table_hbm_overrides=(("zeta", True), ("alpha", False)),
    )
    assert unsorted_lay.effective_host_table_hbm_overrides == (
        ("alpha", False),
        ("zeta", True),
    )
    parsed_lay = models.parse_parallel_layout(
        {
            "tp": 4,
            "ep": 4,
            "execution": "ced",
            "host_table_hbm_overrides": {"ple": False},
        }
    )
    assert parsed_lay.effective_execution == "ced"
    assert parsed_lay.effective_host_table_hbm_overrides == (("ple", False),)

    ced_l = advisor.ParallelLayout(
        tp=1,
        ep=8,
        dp=8,
        execution="ced",
        host_table_hbm_overrides=(("ple", False), ("engram", True)),
    )
    full_l = advisor.ParallelLayout(tp=1, ep=8, dp=8, execution="full")
    assert (
        specs.WorkloadSpec(execution="full").with_layout(ced_l).effective_execution
        == "full"
    )
    assert specs.WorkloadSpec().with_layout(ced_l).effective_execution == "ced"
    assert (
        specs.WorkloadSpec().with_layout(ced_l).with_layout(full_l).effective_execution
        == "full"
    )
    merged = specs.WorkloadSpec(host_table_hbm_overrides=(("ple", True),)).with_layout(
        ced_l
    )
    assert dict(merged.effective_host_table_hbm_overrides) == {
        "engram": True,
        "ple": True,
    }
    assert (
        specs.WorkloadSpec(host_table_hbm_overrides=())
        .with_layout(ced_l)
        .effective_host_table_hbm_overrides
        == ()
    )
    assert (
        specs.WorkloadSpec()
        .with_layout(ced_l)
        .with_layout(full_l)
        .effective_host_table_hbm_overrides
        == ()
    )
    assert build_preset_workload(
        "qwen3.5-397b", "decode", host_table_hbm_overrides=(("engram_l1", False),)
    ).host_table_hbm_overrides == (("engram_l1", False),)

    fwd_profile = build_host_table_profile(
        "override-core-sweep-pair",
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
        host_tables=(build_engram_host_table(),),
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    lay_ovr = advisor.advise_regimes(
        fwd_profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            layout=models.ParallelLayout(
                tp=1,
                dp=8,
                ep=8,
                execution="ced",
                host_table_hbm_overrides=(("engram_l1", True),),
            ),
        ),
    )
    lay_plain = advisor.advise_regimes(
        fwd_profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            layout=models.ParallelLayout(tp=1, dp=8, ep=8),
        ),
    )
    assert lay_ovr.parallelism.execution == "ced"
    assert lay_ovr.parallelism.host_table_hbm_overrides == (("engram_l1", True),)
    assert lay_plain.parallelism.host_table_hbm_overrides == ()
    assert lay_ovr.parallelism.hbm_used_gb > lay_plain.parallelism.hbm_used_gb
    assert (
        lay_ovr.regimes[0].recommended_scope != lay_plain.regimes[0].recommended_scope
    )
    assert lay_ovr.vmem_reference_scope == "whole_step"
    assert lay_plain.vmem_reference_scope == "layer_group"
    wl_wins = advisor.advise_regimes(
        fwd_profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=make_workload(
                execution="full", host_table_hbm_overrides=(("engram_l1", False),)
            ),
            layout=models.ParallelLayout(
                tp=1,
                dp=8,
                ep=8,
                execution="ced",
                host_table_hbm_overrides=(("engram_l1", True),),
            ),
        ),
    )
    assert wl_wins.parallelism.execution == "full"
    assert wl_wins.parallelism.host_table_hbm_overrides == (("engram_l1", False),)


def test_stage_cuts_and_segment_layers() -> None:
    """Verify PP stage cuts, segment_layers breaks, and moe_call_boundary."""
    tpu7x = make_chip()
    engram_l1 = build_engram_host_table(
        name="engram_l1",
        layers=(1,),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=1024.0,
    )
    pp8_prof = build_host_table_profile(
        "pp8-break", num_layers=48, host_tables=(engram_l1,)
    )
    pp8_wl = make_workload("decode", batch=8, tp=1, dp=1, pp=8, context=1024)
    assert vmem.active_layer_groups(pp8_prof, pp8_wl) == (
        (1, 5, 6, 6, 6, 6, 6, 6, 6),
        True,
    )
    cross_pp_wl = replace(pp8_wl, layer_groups=(1, 7, 4, 6, 6, 6, 6, 6, 6))
    assert not scope_map(advisor.advise(pp8_prof, cross_pp_wl, tpu7x).scopes)[
        "layer_group"
    ].feasible

    search_pp8 = advisor.search_layer_groups(pp8_prof, pp8_wl, tpu7x)
    by_g = {c.layer_groups: c for c in search_pp8.candidates}
    assert by_g[(1, 5, 6, 6, 6, 6, 6, 6, 6)].feasible
    assert vmem.stage_layer_cuts(60, 8) == (8, 16, 24, 32, 39, 46, 53)
    assert vmem.stage_layer_cuts(60, 1) == ()
    assert vmem.layer_groups_cross_pp_stages((4,) * 12 + (3,) * 4, 60, 8)
    assert not vmem.layer_groups_cross_pp_stages((4, 4) * 4 + (4, 3) * 4, 60, 8)

    # Reject groups/segments crossing breaks & keep moe_call_boundary.
    engram_l14 = build_engram_host_table(name="engram_l14", layers=(14,))
    prof2 = build_host_table_profile(
        "seg-break", num_layers=40, ced_boundary=20, host_tables=(engram_l1, engram_l14)
    )
    brk = vmem.active_fusion_break_layers(prof2, make_workload("decode", batch=8, tp=8))
    assert vmem.layer_groups_cross_fusion_breaks((20, 20), brk)
    assert not vmem.layer_groups_cross_fusion_breaks((1, 13, 26), brk)
    prof2_moe = models.finalize_model_profile(
        replace(
            prof2,
            name="seg-break-moe",
            num_moe_layers=40,
            num_experts=16,
            top_k=2,
            moe_intermediate_size=1024,
        )
    )
    base_b = make_workload("decode", batch=8, tp=8)
    for target_prof, bad_wl, exp_sub in (
        (prof2, make_workload("decode", batch=8, tp=8, layer_groups=(20, 20)), None),
        (prof2, replace(base_b, segment_layers=10), None),
        (
            prof2_moe,
            replace(
                base_b,
                layer_groups=(20, 20),
                moe_mode="grouped_in_hbm",
                moe_mode_explicit=True,
            ),
            "moe_call_boundary",
        ),
    ):
        lg = scope_map(advisor.advise(target_prof, bad_wl, tpu7x))["layer_group"]
        assert not lg.feasible
        if exp_sub is not None:
            assert exp_sub in lg.reason


def test_layer_group_search_and_row_caps() -> None:
    """Verify prime CED/PP=8 search, fallback, tailoring guide, and row caps."""
    tpu7x = make_chip()
    # Prime CED search picks aligned (17, 23).
    prime_ced = make_profile(
        "prime-ced",
        num_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        ced_boundary=17,
        sparse_attn=make_sparse_spec(
            "csa", window_tokens=128, window_bytes_per_token=1024.0, select_tokens=512
        ),
    )
    ced_srch = advisor.search_layer_groups(
        prime_ced,
        make_workload("prefill", batch=1, isl=4096, tp=8, execution="ced"),
        tpu7x,
    )
    assert ced_srch.best is not None
    assert ced_srch.best.layer_groups == (17, 23)

    # Non-divisible PP=8 respects stage cuts; saturated masked falls back.
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    pp_eight = 8
    q_pp8 = advisor.search_layer_groups(
        q35,
        specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pp=pp_eight),
        tpu7x,
    )
    assert all(c.num_groups >= pp_eight for c in q_pp8.candidates if not c.is_listed)
    assert (4, 4) * 4 + (4, 3) * 4 in {c.layer_groups for c in q_pp8.candidates}

    sat_wl = replace(
        make_workload(
            "decode", batch=512, tp=8, ep=8, context=512, moe_mode="masked_on_chip"
        ),
        moe_mode_explicit=True,
    )
    sat_srch = advisor.search_layer_groups(q35, sat_wl, tpu7x)
    assert sat_srch.best is not None
    assert not sat_srch.beats_per_op
    assert "fall back to per_op" in sat_srch.note
    assert "fall back to per_op" in text_format.format_layer_group_search(sat_srch)

    # Reference scope tailoring_guide & layer_group max_rows_per_call cap.
    tp_tbl_p = build_host_table_profile(
        "lg-row-cap", host_tables=(build_engram_host_table(shard_axis="tp"),)
    )
    row_cap = 32
    uncap_sw = advisor.advise_regimes(
        tp_tbl_p, tpu7x, options=advisor.RegimeSweepOptions(tp=8, dp=1)
    )
    cap_sw = advisor.advise_regimes(
        tp_tbl_p,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            tp=8, dp=1, base_workload=make_workload(max_rows_per_call=row_cap)
        ),
    )
    assert uncap_sw.vmem_reference_scope == "layer_group"
    assert cap_sw.max_vmem_tokens == row_cap < uncap_sw.max_vmem_tokens
    assert "with scope='single_layer'" in uncap_sw.tailoring_guide[1]
    assert "or 'layer_group'" not in uncap_sw.tailoring_guide[1]
    tight_sw = advisor.advise_regimes(
        q35,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            tp=8, base_workload=make_workload(vmem_budget_mib=6.0)
        ),
    )
    assert tight_sw.vmem_reference_scope == "single_layer"
    assert "outside_core_limits" in tight_sw.tailoring_guide[0]


# Heterogeneous PP stage ranking, PCIe H2D overlap, and CostModelPriors.eta_pcie.


def _assert_pp2_ring_peak_hbm(
    prof: models.ModelProfile, wl_pp2: advisor.WorkloadSpec, chip: specs.ChipSpec
) -> None:
    """Verify Stage 1 has zero CSA ring delta while PP=2 peak reports Stage 0 ring."""
    assert prof.sparse_attn is not None
    no_ring = models.finalize_model_profile(
        replace(
            prof,
            name=f"{prof.name}-nr",
            sparse_attn=replace(prof.sparse_attn, kv_owner_ring_bytes_per_req=0),
        )
    )
    p1 = roofline.build_stage_plan(prof, wl_pp2, chip)
    p0 = roofline.build_stage_plan(no_ring, wl_pp2, chip)
    r_s1 = _stage_per_op_io_rank(
        _StageEvalTarget(p1.stages[1], include_pp_handoff=False, stage_plan=p1),
        prof,
        wl_pp2,
        chip,
    )
    nr_s0 = _stage_per_op_io_rank(
        _StageEvalTarget(p0.stages[0], include_pp_handoff=True, stage_plan=p0),
        no_ring,
        wl_pp2,
        chip,
    )
    nr_s1 = _stage_per_op_io_rank(
        _StageEvalTarget(p0.stages[1], include_pp_handoff=False, stage_plan=p0),
        no_ring,
        wl_pp2,
        chip,
    )
    assert r_s1[2] == pytest.approx(nr_s1[2])
    assert (p1.peak_hbm_bytes or 0.0) > max(nr_s0[2], nr_s1[2])


def _make_hybrid_csa_pp2_profile() -> specs.ModelProfile:
    """Build hybrid CSA + host-table PP=2 test profile."""
    s1_idx = tuple(
        specs.SparseCacheOwner(
            layer=i, record_tokens=1.0, record_elems=128, elem_bytes=1.0, users=(i,)
        )
        for i in range(4, 8)
    )
    return make_profile(
        "hyb-pp2",
        num_layers=8,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            select_tokens=256,
            index_heads=4,
            index_dim=64,
            kv_owners=(
                specs.SparseCacheOwner(
                    layer=0,
                    record_tokens=4.0,
                    record_elems=256,
                    elem_bytes=1.0,
                    users=(0, 1, 2, 3),
                ),
            ),
            index_owners=(
                specs.SparseCacheOwner(
                    layer=0,
                    record_tokens=4.0,
                    record_elems=128,
                    elem_bytes=1.0,
                    users=(0, 1, 2, 3),
                ),
                *s1_idx,
            ),
        ),
        host_tables=(
            build_engram_host_table(
                name="s0_t",
                layers=(1, 2),
                h2d_bytes_per_token=64_000_000.0,
                dense_proj_params=200_000_000,
            ),
        ),
    )


def _assert_pp2_div_and_small_cap(
    hyb_p: specs.ModelProfile, h_wl: specs.WorkloadSpec, chip: advisor.ChipSpec
) -> None:
    """Assert divisible-batch remainder and small max_rows_per_call PP=2 coverage."""
    div_wl = replace(h_wl, batch=5, max_rows_per_call=2, dp=1)
    div_plan = roofline.build_stage_plan(hyb_p, div_wl, chip)
    assert div_plan.peak_hbm_bytes is not None
    div_target = _StageEvalTarget(
        div_plan.stages[0], include_pp_handoff=True, stage_plan=div_plan
    )
    unsplit_div = replace(div_wl, max_rows_per_call=0, host_head_fused_us=0.0)
    r_full = _stage_per_op_io_rank(
        div_target, hyb_p, replace(unsplit_div, batch=2), chip
    )
    r_rest = _stage_per_op_io_rank(
        div_target, hyb_p, replace(unsplit_div, batch=1), chip
    )
    div_rank = _stage_per_op_io_rank(div_target, hyb_p, div_wl, chip)
    assert div_rank[0] > 2 * r_full[0]
    assert div_rank[0] == pytest.approx(2 * r_full[0] + r_rest[0])

    small_cap_wl = make_workload(
        "verify", batch=4, spec_tokens=3, max_rows_per_call=2, tp=1, dp=1, pp=2
    )
    small_plan = roofline.build_stage_plan(hyb_p, small_cap_wl, chip)
    assert small_plan.peak_hbm_bytes is not None
    small_target = _StageEvalTarget(
        small_plan.stages[0], include_pp_handoff=True, stage_plan=small_plan
    )
    assert _stage_per_op_io_rank(small_target, hyb_p, small_cap_wl, chip) == (
        pytest.approx(
            _stage_per_op_io_rank(
                small_target, hyb_p, replace(small_cap_wl, max_rows_per_call=0), chip
            )
        )
    )


def test_heterogeneous_pp_stage_ranking_and_peak_hbm() -> None:
    """Verify PP>1 asymmetric stage ranking, peak HBM, final handoff, and row caps."""
    chip = make_chip()
    # Heterogeneous attn/lin PP=2 excludes handoff on Stage 1.
    asym_p = make_profile(
        "het-pp2",
        num_layers=6,
        num_attention_layers=3,
        num_linear_layers=3,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        linear_key_heads=16,
        linear_value_heads=32,
        intermediate_size=2048,
    )
    pp_wl = make_workload(
        "decode", batch=1, tp=8, pp=2, isl=128, osl=128, dispatch_regime="zero_floor"
    )
    plan_a = roofline.build_stage_plan(asym_p, pp_wl, chip)
    assert plan_a.peak_hbm_bytes is not None
    s1 = plan_a.stages[1]
    s1_rank = _stage_per_op_io_rank(
        _StageEvalTarget(s1, include_pp_handoff=False, stage_plan=plan_a),
        asym_p,
        pp_wl,
        chip,
    )
    s1_no = evaluate_scopes_for_context(
        _ScopeContextBuilder(
            asym_p, pp_wl, chip, _StageEvalTarget(s1, include_pp_handoff=False)
        ).build("", None),
        asym_p,
        pp_wl,
    )[0][0]
    s1_yes = evaluate_scopes_for_context(
        _ScopeContextBuilder(
            asym_p, pp_wl, chip, _StageEvalTarget(s1, include_pp_handoff=True)
        ).build("", None),
        asym_p,
        pp_wl,
    )[0][0]
    assert s1_rank[0] == pytest.approx(s1_no.step_bound_us, abs=US_TOL2)
    assert s1_rank[0] < s1_yes.step_bound_us

    # Hybrid CSA + host-table picks slower Stage 0 over Stage 1 owner count.
    hyb_p = _make_hybrid_csa_pp2_profile()
    h_wl = make_workload(
        "decode", batch=8, isl=2048, tp=1, pp=2, dispatch_regime="zero_floor"
    )
    assert (
        roofline.build_stage_plan(
            hyb_p, h_wl, make_chip("hbm")
        ).slowest_stage.stage_index
        == 0
    )

    # Coverage: rest_reqs > 0, per_call == 0, & empty HBM-resident layers=().
    _assert_pp2_div_and_small_cap(hyb_p, h_wl, chip)

    empty_hbm_tbl = build_engram_host_table(
        name="emb",
        layers=(),
        table_bytes_total=800_000_000,
        h2d_bytes_per_token=64.0,
        hbm_resident=True,
    )
    eh_base = build_host_table_profile("empty-hbm-pp2-base", num_layers=8)
    eh_p = build_host_table_profile(
        "empty-hbm-pp2", num_layers=8, host_tables=(empty_hbm_tbl,)
    )
    eh_wl = make_workload("decode", batch=4, tp=2, pp=2)
    assert advisor.advise(eh_p, eh_wl, chip).hbm_used_gb - advisor.advise(
        eh_base, eh_wl, chip
    ).hbm_used_gb == pytest.approx((800_000_000 / 2) / BYTES_PER_GB, abs=GB_TOL)

    # has_final_mixer + window_layers + CSA ring trigger peak_hbm_bytes.
    hc_fin = make_profile(
        "hc-fin",
        num_layers=16,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hyper_connection=specs.HyperConnectionSpec(
            "lowrank", 4, lowrank_dim=512, has_final_mixer=True
        ),
    )
    hc_wl = make_workload("decode", batch=4, tp=2, pp=2, context=1024)
    hc_plan = roofline.build_stage_plan(hc_fin, hc_wl, chip)
    assert hc_plan.peak_hbm_bytes is not None
    assert hc_plan.peak_hbm_bytes == pytest.approx(
        _ScopeContextBuilder(
            hc_fin,
            hc_wl,
            chip,
            _StageEvalTarget(hc_plan.stages[1], include_pp_handoff=False),
        )
        .build("", None)
        .hbm_used
    )
    win_p = make_profile(
        "win-pp2",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        sparse_attn=make_sparse_spec(
            "csa",
            window_tokens=512,
            window_bytes_per_token=1024.0,
            window_layers=(2, 3),
        ),
    )
    assert (
        roofline.build_stage_plan(
            win_p, make_workload("decode", tp=1, pp=2), chip
        ).slowest_stage.stage_index
        == 1
    )
    ring_p = make_profile(
        "ring-pp2",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        sparse_attn=make_sparse_spec(
            "csa",
            kv_owners=(
                specs.SparseCacheOwner(
                    layer=0,
                    record_tokens=4.0,
                    record_elems=128,
                    elem_bytes=1.0,
                    users=(0, 1),
                ),
            ),
            kv_owner_ring_bytes_per_req=2_000_000,
        ),
    )
    _assert_pp2_ring_peak_hbm(
        ring_p, make_workload("decode", batch=4, tp=1, pp=2, context=1024), chip
    )

    # q35 PP4 final stage drops handoff; Stage 1 implicit uses own groups.
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    q_wl = specs.WorkloadSpec(
        phase="decode", batch=4, isl=2048, context=4096, tp=2, ep=2, pp=4
    )
    q_plan = roofline.build_stage_plan(q35, q_wl, chip)
    assert q_plan.slowest_stage.stage_index == q_plan.pp - 1
    exp_ctx = _ScopeContextBuilder(
        q35,
        q_wl,
        chip,
        _StageEvalTarget(q_plan.slowest_stage, include_pp_handoff=False),
    ).build("", None)
    assert not exp_ctx.pp_stage_time
    assert scope_map(advisor.advise(q35, q_wl, chip).scopes)[
        "layer_group"
    ].step_bound_us == (
        scope_map(evaluate_scopes_for_context(exp_ctx, q35, q_wl)[0])[
            "layer_group"
        ].step_bound_us
    )

    s1_heavy_p = build_host_table_profile(
        "pp2-s1-slow",
        num_layers=40,
        host_tables=(
            build_engram_host_table(
                name="s0", layers=(1, 10), h2d_bytes_per_token=10.0
            ),
            build_engram_host_table(
                name="s1", layers=(30,), h2d_bytes_per_token=64_000_000.0
            ),
        ),
    )
    s1_wl = make_workload("decode", batch=4, tp=1, pp=2, context=1024)
    exp_two_groups = 2
    assert (
        scope_map(advisor.advise(s1_heavy_p, s1_wl, chip).scopes)[
            "layer_group"
        ].ops_per_step
        == exp_two_groups
    )


def test_pcie_overlap_eta_pcie_and_collectives() -> None:
    """Verify PCIe scaling, CostModelPriors.eta_pcie, clamp, sharding, & AR."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    v6e = advisor.resolve_chip_spec("v6e")
    assert tpu7x.pcie_h2d_bw_bytes_per_s == 64.0 * BYTES_PER_GB
    exp_cores_t7, exp_cores_v6 = 8, 4
    assert (tpu7x.cores_per_host, v6e.cores_per_host) == (exp_cores_t7, exp_cores_v6)

    # PCIe BW, eta_hbm derating, upper bracket, & CostModelPriors.eta_pcie.
    heavy = build_engram_host_table(
        name="big",
        layers=(1,),
        table_bytes_total=1_000_000_000,
        h2d_bytes_per_token=100_000_000.0,
    )
    pcie_p = make_profile(
        "pcie-dom",
        num_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=1,
        head_dim=64,
        intermediate_size=512,
        host_tables=(heavy,),
    )
    pcie_wl = make_workload("decode", batch=4, tp=1, pp=1, dispatch_regime="zero_floor")
    rep_def = advisor.advise(pcie_p, pcie_wl, tpu7x)
    po = scope_map(rep_def)["per_op"]
    assert po.binding_unit == "pcie"
    assert rep_def.binding_unit == "pcie"
    assert po.step_achievable_us == pytest.approx(
        po.step_bound_us / specs.EfficiencySpec().eta_hbm, rel=0.02
    )
    assert po.step_upper_us == pytest.approx(po.step_bound_us * 2.0, rel=0.02)
    pcie_assump = next(
        a
        for a in rep_def.unresolved_assumptions
        if a["name"] == "pcie_h2d_bw_bytes_per_s"
    )
    assert pcie_assump["unit"] == "GB/s"
    assert pcie_assump["band"] == [32.0, 64.0]
    assert (specs.as_scalar_number(pcie_assump["sensitivity_us"]) or 0.0) > 0.0

    half_eta = 0.5
    same_priors = specs.CostModelPriors(eta_pcie=specs.EfficiencySpec().eta_hbm)
    half_priors = specs.CostModelPriors(eta_pcie=half_eta)
    ev_def = roofline.evaluate_scopes(pcie_p, pcie_wl, tpu7x)
    ev_eq = roofline.evaluate_scopes(pcie_p, pcie_wl, tpu7x, priors=same_priors)
    ev_half = roofline.evaluate_scopes(pcie_p, pcie_wl, tpu7x, priors=half_priors)
    assert (
        scope_map(ev_def)["per_op"].step_achievable_us
        == scope_map(ev_eq)["per_op"].step_achievable_us
    )
    assert (
        scope_map(ev_half)["per_op"].step_bound_us
        == scope_map(ev_def)["per_op"].step_bound_us
    )
    assert (
        scope_map(ev_half)["per_op"].step_achievable_us
        > scope_map(ev_def)["per_op"].step_achievable_us
    )
    for bad_eta in (0.0, 1.5, True):
        with pytest.raises(errors.MegakernelConfigError, match="eta_pcie"):
            specs.CostModelPriors(eta_pcie=cast("float", bad_eta))

    # PCIe counterfactual, PP E2E clamp, & Stage-0 1x PCIe charge.
    ovl_p = make_profile(
        "pcie-ovl",
        num_layers=4,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        host_tables=(
            build_engram_host_table(
                name="h",
                layers=(0, 1, 2, 3),
                table_bytes_total=64_000_000,
                h2d_bytes_per_token=64_000_000.0,
            ),
        ),
    )
    ovl_rep = advisor.advise(
        ovl_p,
        make_workload("decode", batch=16, tp=8, isl=512, dispatch_regime="zero_floor"),
        tpu7x,
    )
    ovl_po = scope_map(ovl_rep.scopes)["per_op"]
    cf = max(ovl_po.hbm_us, ovl_po.pcie_h2d_us, ovl_po.chain_us + ovl_po.comm_us)
    assert ovl_po.step_bound_us - cf == pytest.approx(ovl_po.comm_us, abs=US_TOL2)
    assert ovl_rep.metrics["gain_fact_us"]["value"] == 0.0

    # PP>1 clamp check + single Stage-0 4000 us PCIe H2D charge at 64 GB/s.
    pcie_chip = make_chip(
        "io_only",
        pcie_h2d_bw_bytes_per_s=64.0 * BYTES_PER_GB,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
    )
    s0_t = build_engram_host_table(
        name="s0",
        layers=(1,),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=64_000_000.0,
    )
    s0_p = build_host_table_profile("pp4-s0", num_layers=16, host_tables=(s0_t,))
    z0_p = build_host_table_profile(
        "pp4-z0", num_layers=16, host_tables=(replace(s0_t, h2d_bytes_per_token=0.0),)
    )
    pp4_wl = make_workload("decode", batch=4, tp=1, pp=4, dispatch_regime="zero_floor")
    exp_s0_h2d_us = 4_000.0
    assert (
        float(advisor.advise(s0_p, pp4_wl, pcie_chip).metrics["step_floor_us"]["value"])
        - float(
            advisor.advise(z0_p, pp4_wl, pcie_chip).metrics["step_floor_us"]["value"]
        )
    ) == pytest.approx(exp_s0_h2d_us, abs=US_TOL2)

    # Shard axes (tp/dp_local/tp_dp_local), TP PLE AR, & disagg wire.
    _assert_shard_axes_and_collectives(tpu7x, v6e)


def _assert_shard_axes_and_collectives(
    tpu7x: specs.ChipSpec, v6e: specs.ChipSpec
) -> None:
    """Verify host-table shard axes, TP PLE all-reduce, and P/D state wire."""
    base_sp = build_host_table_profile("shard-base", num_layers=8)
    dp8_wl = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    for axis in ("dp_local", "tp_dp_local"):
        ax_t = build_engram_host_table(
            name=axis,
            layers=(1,),
            table_bytes_total=80_000_000_000,
            h2d_bytes_per_token=0.0,
            hbm_resident=True,
            shard_axis=cast("constants.HostTableShardAxis", axis),
        )
        ax_p = replace(base_sp, host_tables=(ax_t,))
        d_t7 = (
            advisor.advise(ax_p, dp8_wl, tpu7x).hbm_used_gb
            - advisor.advise(base_sp, dp8_wl, tpu7x).hbm_used_gb
        )
        d_v6 = (
            advisor.advise(ax_p, dp8_wl, v6e).hbm_used_gb
            - advisor.advise(base_sp, dp8_wl, v6e).hbm_used_gb
        )
        assert d_v6 == pytest.approx(2.0 * d_t7, abs=2.0 * GB_TOL)

    tp_ple = specs.HostTableBreakSpec(
        name="ple",
        layers=(1, 2),
        table_bytes_total=800_000_000,
        h2d_bytes_per_token=8_000_000.0,
        hbm_resident=True,
        shard_axis="tp",
    )
    tp_p = make_profile(
        "ple-tp",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        host_tables=(tp_ple,),
    )
    un_p = replace(tp_p, host_tables=(replace(tp_ple, shard_axis="dp_local"),))
    tp4_wl = make_workload("decode", batch=4, tp=4, dp=1)
    assert (
        scope_map(advisor.evaluate_scopes(tp_p, tp4_wl, tpu7x))["per_op"].comm_us
        > scope_map(advisor.evaluate_scopes(un_p, tp4_wl, tpu7x))["per_op"].comm_us
    )

    # Disagg handoff state bytes include host_tables state_bytes_per_request.
    ple_st = build_engram_host_table(
        name="ple",
        layers=(2,),
        table_bytes_total=1_048_576,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=250_000,
    )
    st_p = build_host_table_profile("handoff-st", num_layers=8, host_tables=(ple_st,))
    st_base = build_host_table_profile("handoff-st-b", num_layers=8)
    _, sw_st = roofline.compute_disagg_wire_payload_bytes(st_p, 4096)
    _, sw_b = roofline.compute_disagg_wire_payload_bytes(st_base, 4096)
    exp_ple_st = 250_000
    assert sw_st - sw_b == pytest.approx(exp_ple_st)
    reg_st_b = _build_disagg_handoff(st_base, tpu7x, None)
    reg_st_t = _build_disagg_handoff(st_p, tpu7x, None)
    assert reg_st_t.state_wire_mb - reg_st_b.state_wire_mb == pytest.approx(
        exp_ple_st / BYTES_PER_MB, abs=ROUND_HALF_UNIT_HANDOFF_MB
    )

    # PP>1 E2E overlap bound: per_op_ovl_us <= assumed_diff_us and <= base_gain_us.
    ovl_prof = make_profile(
        "pp2-clamp",
        num_layers=8,
        num_attention_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        host_tables=(
            build_engram_host_table(
                name="t5",
                layers=(5,),
                table_bytes_total=100_000_000,
                h2d_bytes_per_token=100_000.0,
            ),
        ),
    )
    ovl_wl = make_workload("decode", batch=8, tp=8, pp=2, context=1024)
    ovl_pp2 = advisor.advise(ovl_prof, ovl_wl, tpu7x)
    ovl_items = [
        a
        for a in ovl_pp2.unresolved_assumptions
        if a["name"] == "per_op_collective_overlap"
    ]
    assert ovl_items
    ovl_v = cast("float", ovl_items[0]["value"])
    eval_res = roofline.evaluate_scopes_with_context(ovl_prof, ovl_wl, tpu7x)
    inputs = verdict._build_eval_inputs(
        ovl_prof, tpu7x, eval_res, verdict.ScopeEvalOptions()
    )
    pp_totals = verdict._resolve_pp_totals(inputs)
    assert pp_totals is not None
    po_base, _ = verdict._resolve_measured_per_op(inputs, pp_totals)
    sel = verdict._select_scopes(inputs, measured_per_op_us=None, pp_totals=pp_totals)
    fastest = sel.fastest
    gap_floor = (
        0.0
        if inputs.eval_workload.op_overhead_us is None
        else inputs.eval_workload.op_overhead_us
    )
    pure_diff_us = max(
        0.0,
        po_base.base_per_op_us
        - (
            fastest.step_bound_us
            - fastest.ops_per_step * gap_floor
            - fastest.host_head_us
        ),
    )
    _, assumed_diff_us = verdict._zero_hop_gain_split(inputs, fastest, pure_diff_us)
    ovl_1stg = verdict._compute_per_op_overlap_us(
        inputs, fastest, po_base.tag, pure_diff_us, assumed_diff_us
    )
    assert 0.0 < ovl_1stg <= assumed_diff_us
    assert (
        verdict._compute_per_op_overlap_us(
            inputs, fastest, po_base.tag, pure_diff_us, 1.0
        )
        == 1.0
    )
    po_view = verdict._ScopeTotalsView.from_totals(pp_totals["per_op"], gap_floor)
    f_view = verdict._ScopeTotalsView.from_totals(pp_totals[fastest.scope], gap_floor)
    _, _, base_gain_us, scale = verdict._pp_pure_and_scale(
        po_view, f_view, fastest, pure_diff_us
    )
    assert ovl_v == pytest.approx(round(ovl_1stg * scale, verdict.ROUND_US_DECIMALS))
    assert ovl_v <= round(base_gain_us, verdict.ROUND_US_DECIMALS)


# HF and preset PLE/Engram parsing and validation.


def test_hf_and_preset_ple_engram_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify HF QSA/PLE extraction, n-gram primes, dilated conv state, & Engram."""
    # PLE prime n-gram table sizing, 0-layer / base=0 guards, _is_prime edges.
    assert not _is_prime(1)
    assert _is_prime(2)
    assert models.compute_ple_table_bytes({"ngram_vocab_size_base": 100}, 0, 2560) == 0
    ple_dim, ng_sz, h_per, div = 2560, 3, 8, 128
    primes_100 = (
        101,
        103,
        107,
        109,
        113,
        127,
        131,
        137,
        139,
        149,
        151,
        157,
        163,
        167,
        173,
        179,
    )
    exp_bytes = (math.ceil(sum(primes_100) / div) * div) * (
        ple_dim // ((ng_sz - 1) * h_per)
    )
    base_ple_ov: dict[str, object] = {
        "intermediate_size": 7680,
        "vocab_size": 248320,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_dim,
        "ple_conv_kernel_size": 4,
        "ngram_vocab_size_base": 100,
        "ngram_size": ng_sz,
        "heads_per_ngram": h_per,
        "make_ngram_vocab_size_divisible_by": div,
    }
    ple_p = models.parse_hf_config_profile(
        make_hf_config(
            "dense", num_layers=8, hidden_size=2560, text_overrides=base_ple_ov
        ),
        name="ple-prime",
    )
    assert ple_p.host_tables[0].table_bytes_total == exp_bytes * constants.BF16_BYTES
    assert ple_p.host_tables[0].h2d_bytes_per_token == pytest.approx(
        float(ple_dim * constants.BF16_BYTES)
    )
    assert ple_p.host_tables[0].replicated_projection is True

    # Dilated conv window state & dtype sensitivity + unsupported dtype rejection.
    int32_b = 4
    for ng, hc, dt, elem_b in (
        (2, None, "bfloat16", 2),
        (4, None, "bfloat16", 2),
        (None, 4, "torch.bfloat16", 2),
        (2, None, "float32", 4),
    ):
        ov = {
            **base_ple_ov,
            "dtype": dt,
            "ngram_vocab_size_base": 0,
            "ple_embed_dim": 1536,
        }
        if ng is not None:
            ov["ngram_size"] = ng
        if hc is not None:
            ov["hc_count"] = hc
            ov["hc_lowrank"] = 64
        ng_eff, hc_eff = (3 if ng is None else ng), (1 if hc is None else hc)
        exp_state = 3 * ng_eff * 2560 * hc_eff * elem_b + (ng_eff - 1) * int32_b
        p_st = models.parse_hf_config_profile(
            make_hf_config("dense", num_layers=8, hidden_size=2560, text_overrides=ov),
            name="ple-st",
        )
        assert p_st.host_tables[0].state_bytes_per_request == exp_state
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Unsupported torch_dtype"
    ):
        models.parse_hf_config_profile(
            make_hf_config(
                "dense",
                num_layers=4,
                hidden_size=512,
                text_overrides={
                    **base_ple_ov,
                    "dtype": "float8_e4m3fn",
                    "ple_embed_dim": 512,
                    "ngram_vocab_size_base": 0,
                },
            ),
            name="ple-bad-dt",
        )
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Unsupported HF model dtype"
    ):
        _model_dtype_elem_bytes("fp8")

    # HF PLE replicated_projection=True vs preset default False & delta.
    tp8_wl = make_workload("decode", batch=8, tp=8, context=1024)
    dense_p = 1 * (4 + 1) * 2560 * 2560
    t_row = {
        "name": "ple",
        "layers": [1],
        "table_bytes_total": 0,
        "h2d_bytes_per_token": 0.0,
        "hbm_resident": True,
        "shard_axis": "tp",
        "state_bytes_per_request": 0,
        "dense_proj_params": dense_p,
    }
    base_e = {
        "num_layers": 4,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 80,
        "intermediate_size": 0,
        "weight_dtype": "bf16",
        "dtype_basis": "config",
    }
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "presets": {
                    "sharded": {**base_e, "host_tables": [dict(t_row)]},
                    "rep": {
                        **base_e,
                        "host_tables": [{**t_row, "replicated_projection": True}],
                    },
                },
                "aliases": {},
            }
        )
    )
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    loaded, _, _, _ = models.load_model_presets()
    w_sh = scope_map(advisor.evaluate_scopes(loaded["sharded"], tp8_wl, make_chip()))[
        "per_op"
    ].step_weight_gb
    w_rp = scope_map(advisor.evaluate_scopes(loaded["rep"], tp8_wl, make_chip()))[
        "per_op"
    ].step_weight_gb
    exp_dgb = (
        (dense_p - math.ceil(dense_p / 8)) * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (w_rp - w_sh) == pytest.approx(exp_dgb, abs=WT_TOL2)
    assert compute_decoder_param_count(loaded["rep"]) > compute_decoder_param_count(
        make_profile(
            "no-ple", num_layers=4, hidden_size=2560, head_dim=80, weight_dtype="bf16"
        )
    )

    # Engram small head_dim rounds up scale byte & hc_mult scales params.
    sm_engram = models.parse_hf_config_profile(
        make_hf_config(
            "dense",
            num_layers=4,
            text_overrides={
                "engram_layer_ids": [1],
                "engram_num_embeddings": [1024],
                "engram_head_dim": 16,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 10,
            },
        ),
        name="sm-eng",
    )
    exp_row_b = 16 + math.ceil(16 / constants.ENGRAM_SCALE_BLOCK_SIZE)
    assert sm_engram.host_tables[0].table_bytes_total == 1024 * exp_row_b
    assert sm_engram.host_tables[0].h2d_bytes_per_token == pytest.approx(
        float(3 * 8 * exp_row_b)
    )
    assert sm_engram.host_tables[0].dense_proj_params == 3 * 8 * 16 * (4 + 1) * 2048
    with pytest.raises(
        models.UnsupportedArchitectureError, match="engram_num_embeddings"
    ):
        models.parse_hf_config_profile(
            make_hf_config(
                "dense",
                num_layers=4,
                text_overrides={"engram_layer_ids": [1], "engram_num_embeddings": [-1]},
            )
        )
    with pytest.raises(models.UnsupportedArchitectureError, match="divisible"):
        models.compute_ple_table_bytes(
            {"ngram_vocab_size_base": 4096, "ngram_size": 3, "heads_per_ngram": 4},
            2,
            250,
        )


@pytest.mark.parametrize(
    ("raw_override", "match"),
    [
        ({"": True}, "non-empty string"),
        ([("", True)], "non-empty string"),
        ([("ple",)], r"\(name, bool\) pair"),
        (123, "mapping or sequence"),
        ((("ple", True), ("ple", False)), "Duplicate"),
    ],
)
def test_host_table_override_parser_rejections(
    raw_override: object, match: str
) -> None:
    """Validate parse_host_table_hbm_overrides rejects malformed override inputs."""
    with pytest.raises(errors.MegakernelConfigError, match=match):
        specs.parse_host_table_hbm_overrides(raw_override)


def test_host_table_validation_and_empty_offload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validate HostTableBreakSpec, presets, unknown & empty-layer offload."""
    assert specs.parse_host_table_hbm_overrides(None) == ()
    with pytest.raises(errors.MegakernelConfigError, match="whitespace"):
        specs.HostTableBreakSpec(
            name=" ple ", layers=(1,), table_bytes_total=0, h2d_bytes_per_token=0.0
        )
    with pytest.raises(errors.MegakernelConfigError, match="shard_axis"):
        specs.HostTableBreakSpec(
            name="ple",
            layers=(1,),
            table_bytes_total=0,
            h2d_bytes_per_token=0.0,
            shard_axis=cast("constants.HostTableShardAxis", "bad"),
        )
    with pytest.raises(errors.MegakernelConfigError, match="lookup_elem_bytes"):
        specs.HostTableBreakSpec(
            name="ple",
            layers=(1,),
            table_bytes_total=0,
            h2d_bytes_per_token=0.0,
            lookup_elem_bytes=0.0,
        )
    with pytest.raises(errors.MegakernelConfigError, match=">= 0"):
        specs.HostTableBreakSpec(
            name="ple", layers=(-1,), table_bytes_total=0, h2d_bytes_per_token=0.0
        )
    with pytest.raises(errors.MegakernelConfigError, match="whitespace"):
        specs.validate_table_overrides_tuple(((" ple ", False),), "ovr")
    with pytest.raises(errors.MegakernelConfigError, match="Duplicate"):
        make_workload(
            "decode",
            host_table_hbm_overrides=(("engram_l1", True), ("engram_l1", False)),
        )
    with pytest.raises(errors.MegakernelConfigError, match="duplicate"):
        make_profile(
            "dup",
            num_layers=8,
            host_tables=(
                build_engram_host_table(name="d"),
                build_engram_host_table(name="d", layers=(2,)),
            ),
        )

    write_single_preset_json(
        tmp_path, {"host_tables": [{"name": "ple", "layers": [1], "unexpected_key": 1}]}
    )
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match="Unknown"):
        models.load_model_presets()

    tpu7x = make_chip()
    empty_t = build_engram_host_table(
        name="empty", layers=(), table_bytes_total=1024, hbm_resident=False
    )
    l0_t = build_engram_host_table(
        name="l0", layers=(0,), table_bytes_total=1024, hbm_resident=False
    )
    l1_t = build_engram_host_table(
        name="l1", layers=(1,), table_bytes_total=1024, hbm_resident=False
    )
    empty_p = make_profile("fam-empty", num_layers=8, host_tables=(empty_t,))
    l0_p = make_profile("fam-l0", num_layers=8, host_tables=(l0_t,))
    l1_p = make_profile("fam-l1", num_layers=8, host_tables=(l1_t,))
    assert "fusion_break" not in empty_p.layer_families
    assert "fusion_break" not in l0_p.layer_families
    assert "fusion_break" in l1_p.layer_families
    with pytest.raises(errors.MegakernelConfigError, match="Unknown host table"):
        advisor.advise(
            l1_p,
            make_workload("decode", tp=8, host_table_hbm_overrides=(("bogus", True),)),
            tpu7x,
        )
    for pp_r in (1, 4):
        with pytest.raises(errors.MegakernelConfigError, match="non-empty layers"):
            advisor.advise(
                empty_p, make_workload("decode", batch=8, tp=1, pp=pp_r), tpu7x
            )
    with pytest.raises(errors.MegakernelConfigError, match="non-empty layers"):
        _ScopeContextBuilder(
            empty_p, make_workload("decode", batch=8, tp=1, pp=1), tpu7x
        ).build("", None)


# CLI flags, listing/explain, recommend_parallelism, and advise_regimes.


def test_cli_host_table_flags_listing_explain_and_errors(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `--host-table-hbm`, `--list-models`, `--explain`, and CLI errors."""
    for bad_arg, match in (
        ("bad_format", "Invalid --host-table-hbm"),
        ("=hbm", "Empty table name"),
        ("ple=disk", "Invalid placement"),
    ):
        with pytest.raises(errors.MegakernelConfigError, match=match):
            cli.main(["--model", "qwen3.5-397b", "--host-table-hbm", bad_arg])

    with pytest.raises(errors.MegakernelConfigError, match="Duplicate override"):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--host-table-hbm",
                "ple=hbm",
                "--host-table-hbm",
                " ple = cpu ",
            ]
        )

    ple_cfg = make_hf_config(
        "dense",
        num_layers=8,
        hidden_size=2560,
        text_overrides={
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ngram_vocab_size_base": 100_000,
        },
    )
    m_name = "syn-cli-ple"
    cfg_path = register_synthetic_config(
        monkeypatch, tmp_path / m_name, m_name, ple_cfg
    )
    _register_preset_override(
        monkeypatch,
        models.parse_hf_config_profile(ple_cfg, name=m_name),
        models.DeploymentPreset(
            decode=models.ParallelLayout(
                tp=8, ep=1, spec_tokens=3, host_table_hbm_overrides=(("ple", False),)
            ),
            prefill=models.ParallelLayout(tp=8, ep=1),
        ),
    )
    listing = cli.format_model_listing()
    assert "host_tables: ple(hbm, layers=[1], axis=tp)" in listing
    assert "host_table_hbm=ple=cpu" in listing

    assert (
        cli.main(
            [
                "--config",
                str(cfg_path),
                "--phase",
                "prefill",
                "--execution",
                "full",
                "--host-table-hbm",
                "ple=false",
                "--json",
            ]
        )
        == 0
    )
    off_js = json.loads(capsys.readouterr().out)
    assert "host_table_summary" not in off_js
    assert _json_scope_map(off_js)["whole_step"]["feasible"] is False

    assert (
        cli.main(
            [
                "--model",
                m_name,
                "--phase",
                "decode",
                "--host-table-hbm",
                "ple=false",
                "--explain",
            ]
        )
        == 0
    )
    exp_out = capsys.readouterr().out
    assert "Host-Table Overrides: ple=cpu" in exp_out
    assert "Host Tables: ple:" in exp_out
    assert "[HOST_TABLE]" in exp_out

    assert (
        cli.main(
            [
                "--model",
                m_name,
                "--regime-sweep",
                "--host-table-hbm",
                "ple=true",
                "--json",
            ]
        )
        == 0
    )
    sw_hbm = json.loads(capsys.readouterr().out)
    assert sw_hbm["regimes"]
    assert (
        cli.main(
            [
                "--model",
                m_name,
                "--regime-sweep",
                "--host-table-hbm",
                "ple=false",
                "--json",
            ]
        )
        == 0
    )
    sw_cpu = json.loads(capsys.readouterr().out)
    assert sw_cpu["vmem_reference_scope"] == "layer_group"
    assert sw_hbm["regimes"] != sw_cpu["regimes"]
    assert (
        cli.main(
            [
                "--model",
                m_name,
                "--search-layer-groups",
                "--host-table-hbm",
                "ple=false",
                "--json",
            ]
        )
        == 0
    )
    sg_cpu = json.loads(capsys.readouterr().out)
    assert sg_cpu["candidates"]
    assert (
        cli.main(
            [
                "--model",
                m_name,
                "--search-layer-groups",
                "--host-table-hbm",
                "ple=true",
                "--json",
            ]
        )
        == 0
    )
    sg_hbm = json.loads(capsys.readouterr().out)
    assert sg_cpu["candidates"] != sg_hbm["candidates"]


def test_host_table_recommend_and_advise_regimes_forwarding(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify recommend_parallelism, advise_regimes, CLI auto-TP, & invalid options."""
    tpu7x = make_chip()
    table_p, kv_p = build_tp_flip_profiles()
    tp_base, tp_doubled = 8, 16
    assert (
        advisor.recommend_parallelism(
            table_p,
            tpu7x,
            options=advisor.ParallelismSearchOptions(
                host_table_hbm_overrides=(("engram_l1", False),)
            ),
        ).tp
        == tp_base
    )
    rec_hbm = advisor.recommend_parallelism(
        table_p,
        tpu7x,
        options=advisor.ParallelismSearchOptions(
            execution="ced", host_table_hbm_overrides=(("engram_l1", True),)
        ),
    )
    assert rec_hbm.tp == tp_doubled
    assert rec_hbm.execution == "ced"
    assert rec_hbm.host_table_hbm_overrides == (("engram_l1", True),)

    small_ps = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    assert (
        advisor.recommend_parallelism(
            kv_p, tpu7x, options=advisor.ParallelismSearchOptions(kv_page_size=small_ps)
        ).tp
        == tp_doubled
    )

    # Requested host_table_hbm_overrides forwards cleanly when tp is None.
    ovr_sw = advisor.advise_regimes(
        table_p,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=make_workload(
                execution="ced", host_table_hbm_overrides=(("engram_l1", True),)
            ),
        ),
    )
    assert ovr_sw.parallelism.tp == tp_doubled
    assert ovr_sw.parallelism.host_table_hbm_overrides == (("engram_l1", True),)
    sel_dec = _select_layouts_for_target(
        _EvalTarget(table_p, tpu7x),
        make_workload("decode"),
        advisor.ParallelismSearchOptions(
            host_table_hbm_overrides=(("engram_l1", True),)
        ),
    )
    assert sel_dec.decode.tp == tp_doubled
    assert sel_dec.decode.host_table_hbm_overrides == (("engram_l1", True),)

    _register_preset_override(
        monkeypatch,
        table_p,
        replace(
            models.DEPLOYMENT_PRESETS["qwen3.5-397b"],
            decode=advisor.ParallelLayout(tp=8, ep=8, spec_tokens=3),
        ),
    )
    assert (
        cli.main(
            [
                "--model",
                table_p.name,
                "--phase",
                "prefill",
                "--execution",
                "ced",
                "--host-table-hbm",
                "engram_l1=hbm",
                "--json",
            ]
        )
        == 0
    )
    cli_hbm = json.loads(capsys.readouterr().out)
    exp_hbm = advisor.advise(
        table_p,
        make_workload(
            "prefill",
            tp=tp_doubled,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
        tpu7x,
    )
    assert cli_hbm["hbm_used_gb"] == exp_hbm.hbm_used_gb

    with pytest.raises(errors.MegakernelConfigError, match="execution"):
        advisor.ParallelismSearchOptions(
            execution=cast("constants.ExecutionMode", "bogus")
        )
    with pytest.raises(errors.MegakernelConfigError, match="bool"):
        advisor.ParallelismSearchOptions(
            host_table_hbm_overrides=cast(
                "tuple[tuple[str, bool], ...]", (("engram_l1", "true"),)
            )
        )
    with pytest.raises(errors.MegakernelConfigError, match="kv_page_size"):
        advisor.ParallelismSearchOptions(kv_page_size=0)


# ---------------------------------------------------------------------------
# Regression locks for layer-group gating, PP stage ranking, and dense prefix
# ---------------------------------------------------------------------------


def test_search_layer_groups_beats_per_op_matches_achievable_and_measured() -> None:
    """Verify search_layer_groups beats_per_op gates on achievable and measured."""
    chip = advisor.resolve_chip_spec("tpu7x")
    kimi = advisor.resolve_model_profile("kimi-k3")
    wl_k3 = specs.WorkloadSpec(
        phase="mixed",
        batch=16,
        isl=4096,
        osl=1024,
        context=4096,
        chunk_size=256,
        tp=8,
        ep=8,
        pp=2,
    )
    sg_k3 = advisor.search_layer_groups(kimi, wl_k3, chip)
    assert sg_k3.best is not None
    assert sg_k3.best.step_bound_us <= sg_k3.per_op_step_bound_us
    assert sg_k3.best.step_achievable_us > sg_k3.per_op_step_achievable_us
    assert not sg_k3.beats_per_op
    assert (
        advisor.advise(
            kimi, replace(wl_k3, layer_groups=sg_k3.best.layer_groups), chip
        ).recommended_scope
        == "per_op"
    )

    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    wl_meas = specs.WorkloadSpec(
        phase="decode",
        batch=16,
        context=4096,
        tp=8,
        ep=8,
        dcp=4,
        kv_split=4,
        per_op_step_us=1000.0,
    )
    sg_meas = advisor.search_layer_groups(q35, wl_meas, chip)
    assert not sg_meas.beats_per_op
    assert advisor.advise(q35, wl_meas, chip).recommended_scope == "per_op"

    wl_w = specs.WorkloadSpec(phase="decode", batch=2176, tp=8, ep=8, pp=8)
    sg_w = advisor.search_layer_groups(q35, wl_w, chip)
    assert not sg_w.beats_per_op
    assert sg_w.best is not None
    assert (
        advisor.advise(
            q35, replace(wl_w, layer_groups=sg_w.best.layer_groups), chip
        ).recommended_scope
        == "per_op"
    )

    no_break_p = make_profile("pp2-no-breaks", num_layers=8)
    no_break_wl = make_workload("decode", tp=8, pp=2)
    for pol in (
        specs.DEFAULT_SEARCH_POLICY,
        specs.SearchPolicy(equal_split_group_counts=(2,)),
    ):
        sg_nb = advisor.search_layer_groups(no_break_p, no_break_wl, chip, policy=pol)
        assert not any(c.label.startswith("fusion-break") for c in sg_nb.candidates)


def test_pp_stage_ranking_per_scope_matches_layer_group_bottleneck() -> None:
    """Verify steady-state PP throughput uses recommended scope's slowest stage."""
    chip = make_chip()
    prof = make_profile(
        "pp-het-stage-bottleneck",
        num_layers=8,
        num_attention_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        host_tables=(
            build_engram_host_table(
                name="s1_a",
                layers=(5,),
                table_bytes_total=100_000_000,
                h2d_bytes_per_token=100.0,
            ),
            build_engram_host_table(
                name="s1_b",
                layers=(6,),
                table_bytes_total=100_000_000,
                h2d_bytes_per_token=100.0,
            ),
        ),
    )
    wl = make_workload(
        "decode", batch=4, tp=8, ep=1, dp=1, pp=2, context=1024, op_overhead_us=20.0
    )
    plan = roofline.build_stage_plan(prof, wl, chip)
    ev = roofline.evaluate_scopes_with_context(prof, wl, chip)
    tot = roofline.evaluate_pipeline_stage_totals(
        prof, ev.eval_workload, chip, ev.estimates, (ev.launch_gap_upper_us, None)
    )
    assert plan.slowest_stage.stage_index == 0
    assert tot["layer_group"].slowest_stage_index == 1
    rep = advisor.advise(prof, wl, chip)
    assert rep.recommended_scope == "layer_group"
    tokens_per_chip = (ev.eval_workload.batch * chip.devices_per_chip) / (wl.tp * wl.pp)
    exp_tput = round(
        tokens_per_chip / (tot["layer_group"].slowest_bound_us * 1e-6),
        verdict.ROUND_US_DECIMALS,
    )
    assert rep.metrics["throughput_tok_s_per_chip"]["value"] == pytest.approx(
        exp_tput, abs=US_TOL2
    )


def test_dense_prefix_placed_on_stage_zero() -> None:
    """Verify dense-prefix MoE places dense layers contiguously on Stage 0."""
    chip = advisor.resolve_chip_spec("tpu7x")
    for slug in ("kimi-k3", "glm-5.2"):
        prof = advisor.resolve_model_profile(slug)
        plan = roofline.build_stage_plan(
            prof, specs.WorkloadSpec(phase="decode", pp=8), chip
        )
        num_dense = prof.num_layers - prof.num_moe_layers
        assert plan.stages[0].moe_layers == plan.stages[0].num_layers - num_dense
        for stage in plan.stages[1:]:
            assert stage.moe_layers == stage.num_layers


def test_pp2_offloaded_host_table_eta_pcie_propagates_across_apis() -> None:
    """Verify CostModelPriors.eta_pcie propagates into PP=2 advise and layer search."""
    chip = make_chip()
    prof = make_profile(
        "pp-host-table-eta-pcie",
        num_layers=8,
        num_attention_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        host_tables=(
            build_engram_host_table(
                name="s1_table",
                layers=(6,),
                table_bytes_total=100_000_000,
                h2d_bytes_per_token=200_000.0,
            ),
        ),
    )
    wl = make_workload(
        "decode", batch=4, tp=8, ep=1, dp=1, pp=2, context=1024, op_overhead_us=20.0
    )
    fast_eta = 0.80
    slow_eta = 0.25
    priors_fast = specs.CostModelPriors(eta_pcie=fast_eta)
    priors_slow = specs.CostModelPriors(eta_pcie=slow_eta)

    rep_fast = advisor.advise(prof, wl, chip, priors=priors_fast)
    rep_slow = advisor.advise(prof, wl, chip, priors=priors_slow)
    slow_scopes = scope_map(rep_slow)
    fast_scopes = scope_map(rep_fast)
    assert slow_scopes["per_op"].step_achievable_us > (
        fast_scopes["per_op"].step_achievable_us
    )
    assert slow_scopes["layer_group"].step_achievable_us > (
        fast_scopes["layer_group"].step_achievable_us
    )
    assert slow_scopes["per_op"].step_bound_us == fast_scopes["per_op"].step_bound_us

    ev_slow = roofline.evaluate_scopes_with_context(
        prof, wl, chip, options=roofline.ScopeEvalOptions(priors=priors_slow)
    )
    tot_slow = roofline.evaluate_pipeline_stage_totals(
        prof,
        ev_slow.eval_workload,
        chip,
        ev_slow.estimates,
        (ev_slow.launch_gap_upper_us, None),
        priors=priors_slow,
    )
    sg_fast = advisor.search_layer_groups(prof, wl, chip, priors=priors_fast)
    sg_slow = advisor.search_layer_groups(prof, wl, chip, priors=priors_slow)
    expected_per_op_achievable = round(
        tot_slow["per_op"].e2e_achievable_us, verdict.ROUND_US_DECIMALS
    )
    assert sg_slow.per_op_step_achievable_us > sg_fast.per_op_step_achievable_us
    assert sg_slow.per_op_step_achievable_us == pytest.approx(
        expected_per_op_achievable, abs=US_TOL2
    )
    assert sg_fast.best is not None
    assert sg_slow.best is not None
    assert sg_slow.best.step_achievable_us > sg_fast.best.step_achievable_us
    rec_scope = rep_slow.recommended_scope
    po_ach = tot_slow["per_op"].e2e_achievable_us
    rec_ach = tot_slow[rec_scope].e2e_achievable_us
    expected_ach_pct = round(100.0 * (po_ach - rec_ach) / po_ach, 2)
    assert rep_slow.metrics["achievable_gain_pct"]["value"] == pytest.approx(
        expected_ach_pct, abs=US_TOL2
    )
    assert (
        rep_slow.metrics["achievable_gain_pct"]["value"]
        < (rep_fast.metrics["achievable_gain_pct"]["value"])
    )
    tokens_per_chip = (ev_slow.eval_workload.batch * chip.devices_per_chip) / (
        wl.tp * wl.pp
    )
    exp_tput = round(
        tokens_per_chip / (tot_slow[rec_scope].slowest_bound_us * 1e-6),
        verdict.ROUND_US_DECIMALS,
    )
    assert rep_slow.metrics["throughput_tok_s_per_chip"]["value"] == pytest.approx(
        exp_tput, abs=US_TOL2
    )


def test_microbatch_split_requests_rejects_oversized_token_per_req() -> None:
    """Verify request microbatching rejects per_call == 0 when tokens_per_req > cap."""
    assert _microbatch_split_requests(2, 16, 4) is None
    assert _microbatch_split_requests(4, 32, 16) == (2, 2, 0)

    prof = make_profile(
        "microbatch-cap",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
    )
    chip = make_chip()
    oversized_wl = make_workload(
        "prefill", batch=2, isl=8, tp=1, chunk_size=0, max_rows_per_call=4
    )
    oversized_scopes = scope_map(advisor.evaluate_scopes(prof, oversized_wl, chip))
    assert oversized_scopes["layer_group"].step_bound_us > 0.0
    assert oversized_scopes["whole_step"].step_bound_us > 0.0

    split_wl = make_workload(
        "verify", batch=4, spec_tokens=7, tp=1, max_rows_per_call=16
    )
    split_lg = scope_map(advisor.evaluate_scopes(prof, split_wl, chip))["layer_group"]
    half_lg = scope_map(
        advisor.evaluate_scopes(
            prof, make_workload("verify", batch=2, spec_tokens=7, tp=1), chip
        )
    )["layer_group"]
    exp_splits = 2
    assert split_lg.ops_per_step == exp_splits
    assert split_lg.num_vmem_splits == exp_splits
    assert split_lg.step_bound_us == pytest.approx(
        2.0 * half_lg.step_bound_us, abs=US_TOL2
    )


def test_host_table_tp_dp_local_sharding_non_degenerate() -> None:
    """Verify distinct HBM and AR billing for tp_dp_local vs tp and dp_local."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    base_p = build_host_table_profile("tp-dp-nondeg", num_layers=8)
    wl = make_workload("decode", batch=8, tp=4, dp=2, context=1024)
    total_bytes = 800_000_000
    h2d_bytes = 8_000_000.0
    deltas: dict[str, tuple[float, float]] = {}
    base_rep = advisor.advise(base_p, wl, tpu7x)
    base_po = scope_map(base_rep.scopes)["per_op"]
    for axis in ("tp", "dp_local", "tp_dp_local"):
        tbl = build_engram_host_table(
            name=f"tbl-{axis}",
            layers=(1,),
            table_bytes_total=total_bytes,
            h2d_bytes_per_token=h2d_bytes,
            hbm_resident=True,
            shard_axis=cast("constants.HostTableShardAxis", axis),
        )
        rep = advisor.advise(replace(base_p, host_tables=(tbl,)), wl, tpu7x)
        po = scope_map(rep.scopes)["per_op"]
        deltas[axis] = (
            rep.hbm_used_gb - base_rep.hbm_used_gb,
            po.comm_us - base_po.comm_us,
        )

    assert deltas["tp"][0] == pytest.approx((total_bytes / 4) / 1e9, abs=0.002)
    assert deltas["dp_local"][0] == pytest.approx((total_bytes / 2) / 1e9, abs=0.002)
    assert deltas["tp_dp_local"][0] == pytest.approx((total_bytes / 8) / 1e9, abs=0.002)
    assert deltas["dp_local"][0] > deltas["tp"][0] > deltas["tp_dp_local"][0]
    assert deltas["tp"][1] > 0.0
    assert deltas["dp_local"][1] == pytest.approx(0.0, abs=US_TOL2)
    assert deltas["tp_dp_local"][1] == pytest.approx(0.0, abs=US_TOL2)


def test_preset_layout_for_single_owner_consistency() -> None:
    """Verify get_deployment_preset and preset_layout_for unify preset selection."""
    assert advisor.get_deployment_preset("nonexistent-preset") is None
    preset = advisor.get_deployment_preset("  Qwen3.5-397B  ")
    assert preset is not None
    assert preset == models.DEPLOYMENT_PRESETS["qwen3.5-397b"]
    assert preset.saturation is not None

    assert advisor.preset_layout_for(preset, phase="prefill") == preset.prefill
    assert advisor.preset_layout_for(preset, phase="prefill", dp=2) == preset.prefill
    for phase in ("decode", "mixed", "verify"):
        typed_phase = cast("advisor.Phase", phase)
        assert advisor.preset_layout_for(preset, phase=typed_phase) == preset.decode
        assert (
            advisor.preset_layout_for(preset, phase=typed_phase, dp=2)
            == preset.saturation
        )
    with pytest.raises(errors.MegakernelConfigError, match="Unsupported phase"):
        advisor.preset_layout_for(preset, phase=cast("advisor.Phase", "bogus"))

    for slug, dep in models.DEPLOYMENT_PRESETS.items():
        mixed_name = slug.upper()
        assert advisor.get_deployment_preset(mixed_name) == dep
        assert (
            verdict.preset_layer_groups(mixed_name, make_workload("prefill"))
            == dep.prefill.layer_groups
        )
        assert (
            verdict.preset_layer_groups(mixed_name, make_workload("decode", dp=1))
            == dep.decode.layer_groups
        )
        expected_dp2 = (
            dep.saturation.layer_groups
            if dep.saturation is not None
            else dep.decode.layer_groups
        )
        assert (
            verdict.preset_layer_groups(mixed_name, make_workload("decode", dp=2))
            == expected_dp2
        )

    listing = advisor.format_model_listing()
    for role, layout in preset.named_layouts():
        assert f"{role}: {layout.label()}" in listing


def test_custom_megacore_cores_per_host_and_host_table_sharding() -> None:
    """Verify Megacore cores_per_host and logical device host-table sharding."""
    t7 = chips.resolve_chip_spec("tpu7x")
    custom_mc = replace(t7, name="custom_mc", supports_megacore=True)
    dual_mc = chips.resolve_chip_spec(custom_mc, megacore=True)
    exp_cores_per_host = constants.CHIPS_PER_HOST * dual_mc.devices_per_chip
    assert dual_mc.cores_per_host == exp_cores_per_host

    base_p = build_host_table_profile("mc-shard-base", num_layers=8)
    dp8_wl = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    tp2_dp8_wl = make_workload("decode", batch=8, tp=2, dp=8, context=1024)
    tbl_bytes = 80_000_000_000
    for axis, wl, exp_div in (
        ("dp_local", dp8_wl, 4),
        ("tp_dp_local", dp8_wl, 4),
        ("dp_local", tp2_dp8_wl, 2),
        ("tp_dp_local", tp2_dp8_wl, 4),
    ):
        tbl = build_engram_host_table(
            name=f"mc-{axis}",
            layers=(1,),
            table_bytes_total=tbl_bytes,
            h2d_bytes_per_token=0.0,
            hbm_resident=True,
            shard_axis=cast("constants.HostTableShardAxis", axis),
        )
        ax_p = replace(base_p, host_tables=(tbl,))
        delta_gb = (
            advisor.advise(ax_p, wl, dual_mc).hbm_used_gb
            - advisor.advise(base_p, wl, dual_mc).hbm_used_gb
        )
        assert delta_gb == pytest.approx((tbl_bytes / exp_div) / 1e9, abs=2.0 * GB_TOL)


def test_ple_and_engram_reuse_hyper_connection_num_streams_and_ple_dtype() -> None:
    """Verify PLE/Engram reuse hyper_connection streams and FP8/BF16 PLE bytes."""
    ple_dim, ng_sz, h_per, div = 2560, 3, 8, 128
    base_ple_ov: dict[str, object] = {
        "intermediate_size": 7680,
        "vocab_size": 248320,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_dim,
        "ple_conv_kernel_size": 4,
        "ngram_vocab_size_base": 100,
        "ngram_size": ng_sz,
        "heads_per_ngram": h_per,
        "make_ngram_vocab_size_divisible_by": div,
    }
    ple_mhc = models.parse_hf_config_profile(
        make_hf_config(
            "dense",
            num_layers=8,
            hidden_size=2560,
            text_overrides={**base_ple_ov, "hc_mult": 4, "hc_sinkhorn_iters": 10},
        ),
        name="ple-mhc",
    )
    int32_b = 4
    exp_mhc_state = 3 * ng_sz * 2560 * 4 * constants.BF16_BYTES + (ng_sz - 1) * int32_b
    assert ple_mhc.host_tables[0].state_bytes_per_request == exp_mhc_state
    assert ple_mhc.host_tables[0].dense_proj_params == 1 * (4 + 1) * 2560 * ple_dim

    eng_lr = models.parse_hf_config_profile(
        make_hf_config(
            "dense",
            num_layers=4,
            text_overrides={
                "engram_layer_ids": [1],
                "engram_num_embeddings": [1024],
                "engram_head_dim": 16,
                "hc_count": 4,
                "hc_lowrank": 64,
            },
        ),
        name="eng-lowrank",
    )
    assert eng_lr.host_tables[0].dense_proj_params == 3 * 8 * 16 * (4 + 1) * 2048

    raw_1b_bytes = models.compute_ple_table_bytes(base_ple_ov, 1, ple_dim)
    text_ple_path = "model.layers.1.ple.ple_embedding.ngram_embedding"
    full_ple_path = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    for tag, q_ov, t_ov in (
        (
            "qwen38_fp8_convert_ignored",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            },
            {},
        ),
        (
            "fp8_regex_exact_match_only",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "modules_to_not_convert": ["re:.*ngram_embedding.*"],
            },
            {},
        ),
        (
            "bare_ngram_embedding",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": ["ngram_embedding"],
            },
            {},
        ),
        (
            "short_ple_path_not_skipped",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "modules_to_not_convert": ["ple.ple_embedding.ngram_embedding"],
            },
            {},
        ),
        (
            "other_non_ple_layer_ignored",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [
                    "model.layers.2.ple.ple_embedding.ngram_embedding",
                    "model.language_model.layers.7.ple.ple_embedding.ngram_embedding",
                ],
            },
            {},
        ),
        ("explicit_float8_e4m3fn", None, {"ple_embedding_dtype": "float8_e4m3fn"}),
    ):
        fp8_ple_p = models.parse_hf_config_profile(
            make_hf_config(
                "dense",
                num_layers=8,
                hidden_size=2560,
                text_overrides={**base_ple_ov, **t_ov},
                quant_overrides=q_ov,
            ),
            name=f"ple-fp8-{tag}",
        )
        assert fp8_ple_p.host_tables[0].lookup_elem_bytes == 1.0
        assert fp8_ple_p.host_tables[0].table_bytes_total == raw_1b_bytes
        assert fp8_ple_p.host_tables[0].h2d_bytes_per_token == pytest.approx(
            float(ple_dim)
        )

    nvfp4_ple_p = models.parse_hf_config_profile(
        make_hf_config(
            "dense",
            num_layers=8,
            hidden_size=2560,
            text_overrides={**base_ple_ov, "ple_embedding_dtype": "nvfp4"},
        ),
        name="ple-nvfp4",
    )
    nvfp4_elem_b = constants.DTYPE_BYTES["nvfp4"]
    assert nvfp4_ple_p.host_tables[0].lookup_elem_bytes == nvfp4_elem_b
    assert nvfp4_ple_p.host_tables[0].table_bytes_total == round(
        raw_1b_bytes * nvfp4_elem_b
    )
    assert nvfp4_ple_p.host_tables[0].h2d_bytes_per_token == pytest.approx(
        float(ple_dim) * nvfp4_elem_b
    )

    with pytest.raises(
        models.UnsupportedArchitectureError, match="ple_embedding_dtype"
    ):
        models.parse_hf_config_profile(
            make_hf_config(
                "dense",
                num_layers=8,
                hidden_size=2560,
                text_overrides={**base_ple_ov, "ple_embedding_dtype": "bfloat16"},
            ),
            name="ple-bad-bf16",
        )

    for tag, q_ov in (
        ("unquantized", None),
        (
            "full_path_vlm_ignored_layers",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [full_ple_path],
            },
        ),
        (
            "full_path_text_modules_to_not_convert",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": None,
                "modules_to_not_convert": [text_ple_path],
            },
        ),
        (
            "empty_ignored_layers_falls_back_to_modules_to_not_convert",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [],
                "modules_to_not_convert": [text_ple_path],
            },
        ),
        (
            "shard_0_ignored_layers",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [f"{text_ple_path}.shard_0"],
            },
        ),
        (
            "vlm_shard_0_ignored_layers",
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [f"{full_ple_path}.shard_0"],
            },
        ),
        (
            "compressed_tensors",
            {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 4, "group_size": 32}}
                },
            },
        ),
        ("mxfp8", {"quant_method": "mxfp8"}),
    ):
        bf16_ple_p = models.parse_hf_config_profile(
            make_hf_config(
                "dense",
                num_layers=8,
                hidden_size=2560,
                text_overrides=base_ple_ov,
                quant_overrides=q_ov,
            ),
            name=f"ple-bf16-{tag}",
        )
        assert bf16_ple_p.host_tables[0].lookup_elem_bytes == float(
            constants.BF16_BYTES
        )
        assert (
            bf16_ple_p.host_tables[0].table_bytes_total
            == raw_1b_bytes * constants.BF16_BYTES
        )
        assert bf16_ple_p.host_tables[0].h2d_bytes_per_token == pytest.approx(
            float(ple_dim * constants.BF16_BYTES)
        )

    mixed_ple_p = models.parse_hf_config_profile(
        make_hf_config(
            "dense",
            num_layers=8,
            hidden_size=2560,
            text_overrides={**base_ple_ov, "ple_layer_ids": [2, 4]},
            quant_overrides={
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": [text_ple_path],
            },
        ),
        name="ple-mixed-fp8-bf16",
    )
    two_layer_1b_bytes = models.compute_ple_table_bytes(base_ple_ov, 2, ple_dim)
    exp_mixed_table_bytes = raw_1b_bytes * constants.BF16_BYTES + (
        two_layer_1b_bytes - raw_1b_bytes
    )
    assert mixed_ple_p.host_tables[0].layers == (1, 3)
    assert mixed_ple_p.host_tables[0].lookup_elem_bytes == pytest.approx(
        (float(constants.BF16_BYTES) + 1.0) / 2.0
    )
    assert mixed_ple_p.host_tables[0].h2d_bytes_per_token == pytest.approx(
        float(ple_dim) * (float(constants.BF16_BYTES) + 1.0)
    )
    assert mixed_ple_p.host_tables[0].table_bytes_total == exp_mixed_table_bytes

    # TP-sharded PLE AllReduce casts FP8 1B->2B BF16 and keeps BF16 at 2B/elem.
    tpu7x = make_chip()
    fp8_tbl = specs.HostTableBreakSpec(
        name="ple",
        layers=(1,),
        table_bytes_total=800_000_000,
        h2d_bytes_per_token=8_000_000.0,
        hbm_resident=True,
        shard_axis="tp",
        lookup_elem_bytes=1.0,
    )
    bf16_tbl = replace(
        fp8_tbl,
        table_bytes_total=1_600_000_000,
        h2d_bytes_per_token=16_000_000.0,
        lookup_elem_bytes=float(constants.BF16_BYTES),
    )
    base_tp_p = build_host_table_profile("ple-ar-parity", num_layers=4)
    tp4_wl = make_workload("decode", batch=4, tp=4, dp=1)
    comm_base = scope_map(advisor.evaluate_scopes(base_tp_p, tp4_wl, tpu7x))[
        "per_op"
    ].comm_us
    comm_fp8 = scope_map(
        advisor.evaluate_scopes(
            replace(base_tp_p, host_tables=(fp8_tbl,)), tp4_wl, tpu7x
        )
    )["per_op"].comm_us
    comm_bf16 = scope_map(
        advisor.evaluate_scopes(
            replace(base_tp_p, host_tables=(bf16_tbl,)), tp4_wl, tpu7x
        )
    )["per_op"].comm_us
    ar_bytes = 4 * 8_000_000.0 * float(constants.BF16_BYTES)
    ar_cost = roofline.compute_all_reduce_transfer_cost(ar_bytes, 4, tpu7x)
    exp_delta_us = (
        ar_cost.transfer_time_s
        + ar_cost.hop_count * tpu7x.collective_latency_s
        + 2.0 * ar_bytes / tpu7x.hbm_bw_bytes_per_s
    ) * constants.MICROSECONDS_PER_SECOND
    assert comm_fp8 - comm_base == pytest.approx(exp_delta_us, abs=US_TOL2)
    assert comm_bf16 - comm_base == pytest.approx(exp_delta_us, abs=US_TOL2)


def test_explicit_layout_merges_host_table_overrides() -> None:
    """Verify explicit layout host-table overrides merge under base and obey clear."""
    tbl_a = specs.HostTableBreakSpec("a", (0,), 1024, 16.0)
    tbl_b = specs.HostTableBreakSpec("b", (1,), 1024, 16.0)
    prof = replace(
        build_host_table_profile("merge-ovr", num_layers=4),
        host_tables=(tbl_a, tbl_b),
    )
    layout = advisor.ParallelLayout(
        tp=8, ep=1, host_table_hbm_overrides=(("a", False), ("b", False))
    )
    sw_merge = advisor.advise_regimes(
        prof,
        make_chip(),
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(host_table_hbm_overrides=(("a", True),)),
            layout=layout,
        ),
    )
    assert sw_merge.regimes
    for entry in sw_merge.regimes:
        wl = specs.workload_spec_from_mapping(entry.workload)
        assert wl.effective_host_table_hbm_overrides == (("a", True), ("b", False))

    sw_clear = advisor.advise_regimes(
        prof,
        make_chip(),
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(host_table_hbm_overrides=()),
            layout=layout,
        ),
    )
    for entry in sw_clear.regimes:
        wl = specs.workload_spec_from_mapping(entry.workload)
        assert wl.effective_host_table_hbm_overrides == ()


@pytest.mark.parametrize(
    ("batch", "max_rows", "expected_flag"),
    [
        (64, 8, "microbatch_rerun"),
        (1024, 0, "above_default_buckets"),
    ],
)
def test_resolve_flags_fires_when_whole_step_infeasible_layer_group_feasible(
    batch: int, max_rows: int, expected_flag: str
) -> None:
    """Verify multi-layer flags fire on feasible layer_group without whole_step."""
    q35 = advisor.resolve_model_profile("qwen3.5-397b")
    wl = specs.WorkloadSpec(
        phase="decode",
        batch=batch,
        max_rows_per_call=max_rows,
        tp=8,
        ep=8,
        pp=2,
        context=4096,
    )
    rep = advisor.advise(q35, wl, make_chip())
    smap = scope_map(rep.scopes)
    assert smap["whole_step"].feasible is False
    assert smap["layer_group"].feasible is True
    assert expected_flag in rep.flags


@pytest.mark.parametrize("execution", ["full", "ced"])
def test_mixed_ple_pp2_per_stage_bytes(execution: constants.ExecutionMode) -> None:
    """Verify mixed FP8/BF16 PLE layers slice resident, read, H2D, and AR per stage."""
    cfg = make_hf_config(
        "dense",
        num_layers=8,
        hidden_size=512,
        text_overrides={
            "intermediate_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "ple_layer_ids": [2, 6],
            "ple_embed_dim": 256,
            "ngram_vocab_size_base": 128,
            "ngram_size": 3,
            "ple_conv_kernel_size": 4,
        },
    )
    cfg["quantization_config"] = {
        "quant_method": "fp8",
        "ignored_layers": ["model.layers.1.ple.ple_embedding.ngram_embedding"],
    }
    prof = models.parse_hf_config_profile(cfg, name="mixed-ple-pp2")
    ple = prof.host_tables[0]
    assert ple.layer_elem_bytes == (2.0, 1.0)
    assert len(ple.layer_table_bytes) == 2
    assert sum(ple.layer_table_bytes) == ple.table_bytes_total

    if execution == "ced":
        kv_o = (specs.SparseCacheOwner(0, 1.0, 64, 1.0, 0.0, "per_rank", ()),)
        sp = make_sparse_spec(
            "csa",
            window_tokens=64,
            window_bytes_per_token=64.0,
            window_layers=tuple(range(8)),
            kv_owners=kv_o,
            shared_kv_mqa=True,
        )
        prof = models.finalize_model_profile(
            replace(prof, sparse_attn=sp, ced_boundary=4, num_kv_heads=1)
        )

    chip = make_chip()
    isl = 1024
    for hbm_on in (True, False):
        wl = replace(
            make_workload("prefill", batch=1, isl=isl, tp=2, pp=2),
            execution=execution,
            host_table_hbm_overrides=(("ple", hbm_on),),
        )
        plan = roofline.build_stage_plan(prof, wl, chip)
        for idx, eb_i in ((0, 2.0), (1, 1.0)):
            b = _ScopeContextBuilder(
                prof, wl, chip, _StageEvalTarget(plan.stages[idx], stage_plan=plan)
            )
            cost, _, ar_calls = b._compute_host_table_context_terms()
            ced_i = 1.0 if (execution == "full" or idx == 0) else 64.0 / isl
            exp_lookup = isl * 256.0 * eb_i * ced_i
            if hbm_on:
                assert cost.read_strict_bytes == pytest.approx(exp_lookup / 2.0)
                assert cost.h2d_bytes == 0.0
                assert cost.comm_bytes == pytest.approx(isl * 256.0 * 2.0 * ced_i)
                assert ar_calls == 1
            else:
                assert cost.h2d_bytes == pytest.approx(exp_lookup)
                assert cost.comm_bytes == 0.0
            if hbm_on:
                b_other = _ScopeContextBuilder(
                    prof,
                    wl,
                    chip,
                    _StageEvalTarget(plan.stages[1 - idx], stage_plan=plan),
                )
                other_cost, _, _ = b_other._compute_host_table_context_terms()
                if idx == 0:
                    assert (cost.resident_bytes - other_cost.resident_bytes) == (
                        pytest.approx(
                            (ple.layer_table_bytes[0] - ple.layer_table_bytes[1]) / 2.0
                        )
                    )


def test_zero_hop_gain_pp_overlap_clamped_to_base_gain() -> None:
    """Verify PP>1 per_op_ovl_e2e_us never exceeds rounded base_gain_us."""
    prof = make_profile(
        "pp-ovl-clamp",
        num_layers=8,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
    )
    chip = make_chip()
    wl = specs.WorkloadSpec(
        phase="decode", batch=1, tp=4, ep=1, pp=2, context=1024, op_overhead_us=0.0
    )
    opts = roofline.ScopeEvalOptions()
    evaluated = roofline.evaluate_scopes_with_context(prof, wl, chip, options=opts)
    inputs = verdict._build_eval_inputs(prof, chip, evaluated, opts)
    smap = scope_map(inputs.estimates)
    po = replace(
        smap["per_op"],
        step_bound_us=100.0,
        roof_floor_us=100.0,
        hbm_us=50.0,
        compute_us=50.0,
        comm_us=50.0,
        host_head_us=0.0,
    )
    lg = replace(
        smap["layer_group"],
        feasible=True,
        step_bound_us=100.0,
        num_vmem_splits=1,
        host_head_us=0.0,
    )
    est_tuple = tuple(
        po if e.scope == "per_op" else (lg if e.scope == "layer_group" else e)
        for e in inputs.estimates
    )
    zero_act_ctx = replace(inputs.scope_context, token_residual_bytes=0.0)
    mod_inputs = replace(inputs, scope_context=zero_act_ctx, estimates=est_tuple)
    # pure_diff_us = 0.006 rounds to 0.01 in _zero_hop_gain_split; scale = 1000 / 0.006.
    baseline = verdict._ResolvedPerOpBaseline(
        base_per_op_us=100.006,
        raw_1stg_us=100.006,
        raw_e2e_us=1200.0,
        band=(100.006, 100.006, 100.006),
        tag="DERIVED",
        source="test",
    )
    selection = verdict._ScopeSelection(
        hbm_fits=True,
        hbm_pool_overflow=False,
        divisibility_reasons=(),
        fastest=lg,
        core_ready=po,
        runner_up=po,
        upper_winner=lg,
    )
    pp_totals = {
        "per_op": roofline.PipelineScopeTotals(1200.0, 1200.0, 1200.0, 16, 0.0),
        "layer_group": roofline.PipelineScopeTotals(200.0, 200.0, 200.0, 2, 0.0),
    }
    gains = verdict._compute_gains_and_throughput(
        mod_inputs, selection, baseline, pp_totals=cast("Any", pp_totals)
    )
    assert gains.per_op_overlap_us > 0.0
    assert gains.per_op_overlap_e2e_us == pytest.approx(1000.0)
