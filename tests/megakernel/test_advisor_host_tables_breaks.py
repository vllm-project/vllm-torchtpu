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
import re
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_HANDOFF_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_engram_host_table,
    build_host_table_profile,
    build_override_sweep_pair,
    build_preset_workload,
    build_tp_flip_profiles,
    make_chip,
    make_hf_config,
    make_profile,
    make_sparse_spec,
    make_workload,
    minimal_valid_core_layout,
    register_synthetic_config,
    scope_map,
    write_single_preset_json,
)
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
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class PresetDecodeBaseline(NamedTuple):
    """Per-scope decode baseline snapshot fields for one shipped preset."""

    step_bound_us: float
    step_floor_strict_us: float
    step_achievable_us: float
    hbm_used_gb: float
    max_vmem_tokens: int
    num_vmem_splits: int


# Snapshot provenance: `advisor.advise(model_slug, WorkloadSpec(phase="decode",
# batch=16).with_layout(DEPLOYMENT_PRESETS[model_slug].decode), "tpu7x")` against
# the `tpu7x` chip spec (`pltpu.get_tpu_info_for_chip` via `vllm_torchtpu.tpu_info`).
THREE_PRESET_DECODE_BASELINES: dict[str, dict[str, PresetDecodeBaseline]] = {
    "qwen3.5-397b": {
        "per_op": PresetDecodeBaseline(4738.01, 1275.24, 8100.37, 49.884, 3328, 1),
        "single_layer": PresetDecodeBaseline(4725.26, 1262.49, 7322.38, 49.884, 414, 1),
        "layer_group": PresetDecodeBaseline(4271.88, 798.88, 6582.73, 49.884, 414, 1),
        "whole_step": PresetDecodeBaseline(4271.88, 798.88, 6582.73, 49.884, 414, 1),
    },
    "kimi-k3": {
        "per_op": PresetDecodeBaseline(8233.12, 5058.56, 15138.48, 55.136, 1901, 1),
        "single_layer": PresetDecodeBaseline(
            8198.53, 5023.97, 13221.39, 55.136, 290, 1
        ),
        "layer_group": PresetDecodeBaseline(5809.1, 3185.62, 9752.31, 55.136, 290, 1),
        "whole_step": PresetDecodeBaseline(5809.1, 3185.62, 9752.31, 55.136, 290, 1),
    },
    "glm-5.2": {
        "per_op": PresetDecodeBaseline(7420.18, 2537.66, 11038.63, 48.394, 2218, 1),
        "single_layer": PresetDecodeBaseline(7284.37, 2401.85, 9914.31, 48.394, 295, 1),
        "layer_group": PresetDecodeBaseline(7122.54, 2051.8, 9550.77, 48.394, 295, 1),
        "whole_step": PresetDecodeBaseline(7122.54, 2051.8, 9550.77, 48.394, 295, 1),
    },
}


SPEC_NONNEG_TUPLE_BUILDERS: dict[str, Callable[[tuple[int, ...]], object]] = {
    "SparseCacheOwner.users": lambda val: specs.SparseCacheOwner(layer=0, users=val),
    "SparseAttnSpec.window_layers": lambda val: specs.SparseAttnSpec(
        kind="msa", window_layers=val
    ),
    "HostTableBreakSpec.layers": lambda val: specs.HostTableBreakSpec(
        name="ple", layers=val, table_bytes_total=0, h2d_bytes_per_token=0.0
    ),
}

CSA_HOST_LAYER_TEST_LAYERS = 8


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


def test_fusion_break_blocks_whole_step_and_partitions_layer_groups() -> None:
    """Verify host-table and CED fusion breaks, overrides, and plan_error priority."""
    engram_l1 = build_engram_host_table()
    engram_l14 = build_engram_host_table(
        name="engram_l14",
        layers=(14,),
        table_bytes_total=101_380_404_048,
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
    decode_workload = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    assert hash(decode_workload) == hash(
        make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    )
    break_layers = vmem.active_fusion_break_layers(profile, decode_workload)
    assert break_layers == (1, 14)
    assert vmem.fusion_break_layer_groups(40, break_layers) == (1, 13, 26)

    tpu7x = make_chip()
    decode_report = advisor.advise(profile, decode_workload, tpu7x)
    decode_scopes = scope_map(decode_report.scopes)
    assert not decode_scopes["whole_step"].feasible
    assert (
        decode_scopes["whole_step"].reason
        == "Fusion break at host-table or CED boundary"
    )
    assert decode_scopes["whole_step"].support == "outside_core_limits"
    assert "fusion_break" in decode_scopes["whole_step"].blockers
    assert decode_scopes["layer_group"].feasible
    expected_three_groups = 3
    assert decode_scopes["layer_group"].ops_per_step == expected_three_groups

    error_report = advisor.advise(
        profile, decode_workload, tpu7x, plan_error="custom_planner_failure"
    )
    error_scopes = scope_map(error_report.scopes)
    assert not error_scopes["whole_step"].feasible
    assert error_scopes["whole_step"].reason == "custom_planner_failure"
    assert "fusion_break" in error_scopes["whole_step"].blockers
    assert "planner_rejected" in error_scopes["whole_step"].blockers

    hbm_all_workload = replace(
        decode_workload,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    assert vmem.active_fusion_break_layers(profile, hbm_all_workload) == ()
    hbm_report = advisor.advise(profile, hbm_all_workload, tpu7x)
    expected_added_gb = (
        (engram_l1.table_bytes_total + engram_l14.table_bytes_total) / 8 / BYTES_PER_GB
    )
    # Two 3-decimal hbm_used_gb terms enter the difference -> 10^-3 GB bound.
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert hbm_report.hbm_used_gb - decode_report.hbm_used_gb == pytest.approx(
        expected_added_gb, abs=gb_rounding_bound
    )
    assert scope_map(hbm_report.scopes)["whole_step"].feasible
    assert "fusion_break" not in scope_map(hbm_report.scopes)["whole_step"].blockers

    prefill_full_workload = make_workload(
        "prefill",
        execution="full",
        batch=8,
        isl=4096,
        tp=1,
        dp=8,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    prefill_ced_workload = replace(prefill_full_workload, execution="ced")
    ced_breaks = vmem.active_fusion_break_layers(profile, prefill_ced_workload)
    assert ced_breaks == (20,)
    assert vmem.fusion_break_layer_groups(40, ced_breaks) == (20, 20)
    full_report = advisor.advise(profile, prefill_full_workload, tpu7x)
    ced_report = advisor.advise(profile, prefill_ced_workload, tpu7x)
    assert not scope_map(ced_report.scopes)["whole_step"].feasible
    assert (
        scope_map(ced_report.scopes)["per_op"].compute_us
        < scope_map(full_report.scopes)["per_op"].compute_us
    )


def test_hf_qsa_ple_host_tables_and_dense_proj_params() -> None:
    """Verify HF QSA/PLE host table extraction and decoder projection param count."""
    qsa_ple_skip_modules = [
        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
        for layer_idx in range(3, 48, 4)
    ]
    qsa_ple_layer_types = [
        layer_token
        for _ in range(12)
        for layer_token in (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        )
    ]
    qsa_ple_config = make_hf_config(
        "moe",
        num_layers=48,
        hidden_size=2560,
        moe_intermediate_size=640,
        num_experts=512,
        text_overrides={
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": qsa_ple_layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts_per_tok": 10,
            "shared_expert_intermediate_size": 640,
            "output_gate_type": "sigmoid",
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "split_ngram_parts": 128,
        },
        quant_overrides={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": qsa_ple_skip_modules,
        },
    )
    qsa_ple_profile = models.parse_hf_config_profile(
        qsa_ple_config, name="qsa-ple-host-tables"
    )
    assert len(qsa_ple_profile.host_tables) == 1
    assert qsa_ple_profile.host_tables[0].layers == (1,)
    assert qsa_ple_profile.host_tables[0].hbm_resident

    qsa_ple_without_table = replace(qsa_ple_profile, host_tables=())
    assert (
        roofline.compute_decoder_param_count(qsa_ple_profile)
        - roofline.compute_decoder_param_count(qsa_ple_without_table)
        == qsa_ple_profile.host_tables[0].dense_proj_params
    )


@pytest.mark.parametrize(
    "model_slug",
    list(THREE_PRESET_DECODE_BASELINES),
)
def test_three_base_presets_decode_pricing_matches_baseline(model_slug: str) -> None:
    """Assert zero decode pricing drift across all three shipped base presets."""
    # Two rounded terms enter each float comparison: live output and baseline snapshot.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    scope_baselines = THREE_PRESET_DECODE_BASELINES[model_slug]
    deployment = models.DEPLOYMENT_PRESETS[model_slug]
    decode_layout = deployment.decode
    workload = specs.WorkloadSpec(phase="decode", batch=16).with_layout(decode_layout)
    report_result = advisor.advise(model_slug, workload, "tpu7x")
    for scope_estimate in report_result.scopes:
        baseline = scope_baselines[scope_estimate.scope]
        assert scope_estimate.step_bound_us == pytest.approx(
            baseline.step_bound_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} step_bound_us"
        assert scope_estimate.step_floor_strict_us == pytest.approx(
            baseline.step_floor_strict_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} strict"
        assert scope_estimate.step_achievable_us == pytest.approx(
            baseline.step_achievable_us, abs=us_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} achievable"
        assert report_result.hbm_used_gb == pytest.approx(
            baseline.hbm_used_gb, abs=gb_rounding_bound
        ), f"{model_slug} {scope_estimate.scope} hbm_used_gb"
        assert scope_estimate.max_vmem_tokens == baseline.max_vmem_tokens, (
            f"{model_slug} {scope_estimate.scope} max_vmem"
        )
        assert scope_estimate.num_vmem_splits == baseline.num_vmem_splits, (
            f"{model_slug} {scope_estimate.scope} splits"
        )


def test_cli_execution_and_host_table_wiring(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `--execution` and `--host-table-hbm` effects in CLI JSON."""
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--execution",
            "ced",
            "--host-table-hbm",
            "ple=false",
            "--host-table-hbm",
            "engram_l1=true",
        ]
    )
    assert parsed.execution == "ced"
    assert parsed.host_table_hbm == ["ple=false", "engram_l1=true"]

    ple_config = make_hf_config(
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
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 100_000,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
        },
    )
    ple_model = "synthetic-ple-table-model"
    # No shipped preset has a host table, and --config only accepts registered presets.
    ple_config_path = register_synthetic_config(
        monkeypatch, tmp_path / ple_model, ple_model, ple_config
    )
    ple_cli_results: dict[str, dict[str, dict[str, object]]] = {}
    for ple_hbm_flag in ("false", "true"):
        assert (
            cli.main(
                [
                    "--config",
                    str(ple_config_path),
                    "--phase",
                    "prefill",
                    "--execution",
                    "full",
                    "--host-table-hbm",
                    f"ple={ple_hbm_flag}",
                    "--json",
                ]
            )
            == 0
        )
        cli_payload = json.loads(capsys.readouterr().out)
        assert cli_payload["model"] == ple_model
        ple_cli_results[ple_hbm_flag] = _json_scope_map(cli_payload)

    assert ple_cli_results["false"]["whole_step"]["feasible"] is False
    assert "fusion_break" in (
        specs.as_sequence(ple_cli_results["false"]["whole_step"]["blockers"]) or ()
    )
    expected_ple_groups = 2
    assert (
        ple_cli_results["false"]["layer_group"]["ops_per_step"] == expected_ple_groups
    )
    assert ple_cli_results["true"]["whole_step"]["feasible"] is True
    assert "fusion_break" not in (
        specs.as_sequence(ple_cli_results["true"]["whole_step"]["blockers"]) or ()
    )


def test_cli_rejects_invalid_host_table_hbm_format() -> None:
    """Verify malformed `--host-table-hbm` raises MegakernelConfigError."""
    with pytest.raises(
        errors.MegakernelConfigError,
        match="Invalid --host-table-hbm 'bad_format'",
    ):
        cli.main(["--model", "qwen3.5-397b", "--host-table-hbm", "bad_format"])


def test_parse_parallel_layout_execution_and_host_tables() -> None:
    """Verify layout parsing and core clamping preserve host-table HBM overrides."""
    layout = models.parse_parallel_layout(
        {
            "tp": 1,
            "ep": 8,
            "dp": 8,
            "execution": "ced",
            "host_table_hbm_overrides": {"ple": False},
        }
    )
    assert layout.execution == "ced"
    assert layout.host_table_hbm_overrides == (("ple", False),)
    clamped = minimal_valid_core_layout(layout)
    assert clamped.host_table_hbm_overrides == (("ple", False),)

    with pytest.raises(errors.MegakernelConfigError, match="execution must be one of"):
        models.parse_parallel_layout({"tp": 1, "ep": 1, "execution": "bogus"})


def test_with_layout_propagates_execution_and_table_overrides() -> None:
    """Verify with_layout aligns batch, propagates overrides, and sweeps honor them."""
    expected_dp_batch = 8
    assert specs.align_batch_to_dp(1, 8) == expected_dp_batch
    layout = advisor.ParallelLayout(
        tp=1,
        ep=8,
        dp=8,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
    )
    aligned_workload = specs.WorkloadSpec(phase="prefill", batch=1).with_layout(
        layout, align_batch=True
    )
    assert aligned_workload.batch == expected_dp_batch
    assert aligned_workload.effective_execution == "ced"
    assert aligned_workload.effective_host_table_hbm_overrides == (("engram_l1", True),)

    preset_override_workload = build_preset_workload(
        "qwen3.5-397b",
        "decode",
        host_table_hbm_overrides=(("engram_l1", False),),
    )
    assert preset_override_workload.host_table_hbm_overrides == (("engram_l1", False),)

    (
        _profile,
        _tpu7x,
        ced_override_parallelism,
        ced_override_sweep,
        no_override_sweep,
    ) = build_override_sweep_pair("override-core-sweep-pair")
    assert ced_override_parallelism.execution == "ced"
    assert ced_override_sweep.parallelism.host_table_hbm_overrides == (
        ("engram_l1", True),
    )
    assert no_override_sweep.parallelism.host_table_hbm_overrides == ()
    assert ced_override_sweep.vmem_reference_scope == "layer_group"


def test_layer_group_honors_max_rows_per_call_and_reference_scope() -> None:
    """Verify layer_group microbatches at max_rows_per_call and sets ref scope."""
    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "layer-group-row-cap-test", host_tables=(engram_l1,)
    )
    tpu7x = make_chip()
    sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=8, dp=1),
    )
    max_rows_cap = 32
    capped_sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(
            tp=8,
            dp=1,
            base_workload=make_workload(max_rows_per_call=max_rows_cap),
        ),
    )
    assert sweep.vmem_reference_scope == "layer_group"
    assert capped_sweep.vmem_reference_scope == "layer_group"
    assert capped_sweep.max_vmem_tokens == max_rows_cap < sweep.max_vmem_tokens

    uncapped_workload = make_workload("decode", batch=64, tp=8, context=8192)
    capped_workload = replace(uncapped_workload, max_rows_per_call=max_rows_cap)
    uncapped = scope_map(advisor.evaluate_scopes(profile, uncapped_workload, tpu7x))
    capped = scope_map(advisor.evaluate_scopes(profile, capped_workload, tpu7x))
    assert uncapped["layer_group"].feasible
    assert capped["layer_group"].max_vmem_tokens == max_rows_cap
    assert (
        capped["layer_group"].num_vmem_splits > uncapped["layer_group"].num_vmem_splits
    )
    for scope_name in ("per_op", "single_layer"):
        assert (
            capped[scope_name].max_vmem_tokens == uncapped[scope_name].max_vmem_tokens
        )
        assert (
            capped[scope_name].num_vmem_splits == uncapped[scope_name].num_vmem_splits
        )
        assert capped[scope_name].step_bound_us == uncapped[scope_name].step_bound_us


def test_with_layout_preserves_explicit_execution_and_merges_table_overrides() -> None:
    """Verify with_layout keeps explicit execution and merges table overrides."""
    ced_layout = advisor.ParallelLayout(tp=1, ep=8, dp=8, execution="ced")
    full_layout = advisor.ParallelLayout(tp=1, ep=8, dp=8, execution="full")
    ple_cpu_layout = advisor.ParallelLayout(
        tp=8, ep=8, dp=1, host_table_hbm_overrides=(("ple", False),)
    )
    empty_layout = advisor.ParallelLayout(tp=8, ep=8, dp=1)
    mixed_layout = advisor.ParallelLayout(
        tp=8,
        ep=8,
        dp=1,
        host_table_hbm_overrides=(("ple", False), ("engram", True)),
    )

    assert (
        specs.WorkloadSpec(execution="full").with_layout(ced_layout).effective_execution
        == "full"
    )
    assert specs.WorkloadSpec().with_layout(ced_layout).effective_execution == "ced"
    assert (
        specs.WorkloadSpec()
        .with_layout(ced_layout)
        .with_layout(full_layout)
        .effective_execution
        == "full"
    )
    assert (
        replace(specs.WorkloadSpec(), batch=32)
        .with_layout(ced_layout)
        .effective_execution
        == "ced"
    )
    assert (
        replace(specs.WorkloadSpec(), execution="ced")
        .with_layout(full_layout)
        .effective_execution
        == "ced"
    )
    assert (
        replace(
            specs.WorkloadSpec().with_layout(ced_layout), execution="full"
        ).effective_execution
        == "full"
    )

    assert replace(
        specs.WorkloadSpec(), host_table_hbm_overrides=(("ple", True),)
    ).with_layout(ple_cpu_layout).effective_host_table_hbm_overrides == (("ple", True),)
    merged_workload = specs.WorkloadSpec(
        host_table_hbm_overrides=(("ple", True),)
    ).with_layout(mixed_layout)
    assert dict(merged_workload.effective_host_table_hbm_overrides) == {
        "ple": True,
        "engram": True,
    }
    assert (
        specs.WorkloadSpec()
        .with_layout(ple_cpu_layout)
        .with_layout(empty_layout)
        .effective_host_table_hbm_overrides
        == ()
    )
    assert (
        specs.WorkloadSpec(host_table_hbm_overrides=())
        .with_layout(ple_cpu_layout)
        .effective_host_table_hbm_overrides
        == ()
    )


def test_ple_table_bytes_derived_from_hf_ngram_config() -> None:
    """Verify PLE table bytes are derived from HF n-gram vocab base, size, and heads."""
    ple_embed_dim = 2560
    ngram_size = 3
    heads_per_ngram = 8
    ngram_divisible_by = 128
    # One PLE layer needs (ngram_size - 1) * heads_per_ngram = 16 consecutive
    # primes >= 100 (101..179); sum = 2206 -> aligned to 2304 rows of width 160.
    expected_primes = (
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
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    aligned_vocab_rows = (
        math.ceil(sum(expected_primes) / ngram_divisible_by) * ngram_divisible_by
    )
    shard_dim = ple_embed_dim // ngram_heads
    expected_ple_bytes = aligned_vocab_rows * shard_dim
    base_ple_overrides: dict[str, object] = {
        "intermediate_size": 7680,
        "vocab_size": 248320,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_vocab_size_base": 100,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "make_ngram_vocab_size_divisible_by": ngram_divisible_by,
    }
    base_config = make_hf_config(
        "dense", num_layers=8, hidden_size=2560, text_overrides=base_ple_overrides
    )
    ple_profile = models.parse_hf_config_profile(base_config, name="ple-prime-vocab")
    assert ple_profile.host_tables[0].table_bytes_total == expected_ple_bytes

    smaller_vocab_config = make_hf_config(
        "dense",
        num_layers=8,
        hidden_size=2560,
        text_overrides={**base_ple_overrides, "ngram_vocab_size_base": 10},
    )
    smaller_profile = models.parse_hf_config_profile(
        smaller_vocab_config, name="ple-small"
    )
    # 16 primes >= 10 (11..71); sum = 622 -> aligned to 640 rows of width 160.
    expected_small_primes = (
        11,
        13,
        17,
        19,
        23,
        29,
        31,
        37,
        41,
        43,
        47,
        53,
        59,
        61,
        67,
        71,
    )
    expected_small_rows = (
        math.ceil(sum(expected_small_primes) / ngram_divisible_by) * ngram_divisible_by
    )
    assert smaller_profile.host_tables[0].table_bytes_total == (
        expected_small_rows * shard_dim
    )

    wider_ngram_config = make_hf_config(
        "dense",
        num_layers=8,
        hidden_size=2560,
        text_overrides={**base_ple_overrides, "ngram_size": 5, "heads_per_ngram": 4},
    )
    wider_profile = models.parse_hf_config_profile(wider_ngram_config, name="ple-wider")
    # 16 primes >= 100; align sum to 128-row boundary with width 2560 / 16 = 160.
    wider_ngram_heads = 16
    wider_aligned_rows = (
        math.ceil(sum(expected_primes[:wider_ngram_heads]) / ngram_divisible_by)
        * ngram_divisible_by
    )
    wider_shard_dim = ple_embed_dim // wider_ngram_heads
    assert wider_profile.host_tables[0].table_bytes_total == (
        wider_aligned_rows * wider_shard_dim
    )


def test_layer_group_tailoring_guide_recommends_single_layer() -> None:
    """Verify layer_group ref scope avoids repeating layer_group in mid hint."""
    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "layer-group-guide-test", host_tables=(engram_l1,)
    )
    tpu7x = make_chip()
    sweep = advisor.advise_regimes(
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=8, dp=1),
    )
    assert sweep.vmem_reference_scope == "layer_group"
    mid_regime_hint = sweep.tailoring_guide[1]
    assert "with scope='single_layer'" in mid_regime_hint
    assert "or 'layer_group'" not in mid_regime_hint


def test_pcie_h2d_bw_scales_offload_latency_and_validates_positive() -> None:
    """Verify host-table offload H2D time uses ChipSpec.pcie_h2d_bw_bytes_per_s."""
    tpu7x = make_chip()
    expected_default_pcie_bw = 64.0 * BYTES_PER_GB
    assert tpu7x.pcie_h2d_bw_bytes_per_s == expected_default_pcie_bw

    engram_l1 = build_engram_host_table(shard_axis="tp")
    profile = build_host_table_profile(
        "pcie-bw-test", num_layers=8, host_tables=(engram_l1,)
    )
    workload = make_workload(
        "decode", batch=1024, tp=8, context=1024, dispatch_regime="zero_floor"
    )
    slow_chip = make_chip(
        "io_only",
        pcie_h2d_bw_bytes_per_s=32.0 * BYTES_PER_GB,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
    )
    fast_chip = make_chip(
        "io_only",
        pcie_h2d_bw_bytes_per_s=64.0 * BYTES_PER_GB,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
    )
    slow_per_op = scope_map(advisor.evaluate_scopes(profile, workload, slow_chip))[
        "per_op"
    ]
    fast_per_op = scope_map(advisor.evaluate_scopes(profile, workload, fast_chip))[
        "per_op"
    ]
    assert slow_per_op.binding_unit == "pcie"
    assert fast_per_op.binding_unit == "pcie"
    assert slow_per_op.step_bound_us > fast_per_op.step_bound_us > 0.0
    # slow_per_op contributes 1 half-unit and 2 * fast_per_op contributes 2 half-units.
    pcie_bw_us_rounding_bound = 3.0 * ROUND_HALF_UNIT_US
    assert slow_per_op.step_bound_us == pytest.approx(
        2.0 * fast_per_op.step_bound_us, abs=pcie_bw_us_rounding_bound
    )

    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"requires finite pcie_h2d_bw_bytes_per_s > 0, got 0\.0",
    ):
        advisor.resolve_chip_spec(replace(tpu7x, pcie_h2d_bw_bytes_per_s=0.0))


def test_layer_group_and_search_reject_groups_crossing_fusion_breaks() -> None:
    """Verify layer_group and search_layer_groups reject partitions crossing breaks."""
    host_table_one = build_engram_host_table()
    host_table_fourteen = build_engram_host_table(
        name="engram_l14",
        layers=(14,),
        table_bytes_total=101_380_404_048,
    )
    profile_with_tables = build_host_table_profile(
        "fusion-break-group-guard",
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
        host_tables=(host_table_one, host_table_fourteen),
    )
    expected_breaks = (1, 14)
    aligned_groups = (1, 13, 26)
    assert vmem.layer_groups_cross_fusion_breaks((40,), expected_breaks)
    assert vmem.layer_groups_cross_fusion_breaks((20, 20), expected_breaks)
    assert not vmem.layer_groups_cross_fusion_breaks(aligned_groups, expected_breaks)

    tpu7x_chip = make_chip()
    base_decode_workload = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    for straddling_groups in ((40,), (20, 20)):
        straddling_report = advisor.advise(
            profile_with_tables,
            replace(base_decode_workload, layer_groups=straddling_groups),
            tpu7x_chip,
        )
        layer_group_scope = scope_map(straddling_report.scopes)["layer_group"]
        assert not layer_group_scope.feasible
        assert layer_group_scope.support == "outside_core_limits"
        assert "fusion_break" in layer_group_scope.blockers

    aligned_report = advisor.advise(
        profile_with_tables,
        replace(base_decode_workload, layer_groups=aligned_groups),
        tpu7x_chip,
    )
    aligned_layer_group = scope_map(aligned_report.scopes)["layer_group"]
    assert aligned_layer_group.feasible
    assert "fusion_break" not in aligned_layer_group.blockers

    search_report = advisor.search_layer_groups(
        profile_with_tables, base_decode_workload, tpu7x_chip
    )
    candidate_partitions = {
        candidate.layer_groups: candidate for candidate in search_report.candidates
    }
    assert aligned_groups in candidate_partitions
    assert candidate_partitions[aligned_groups].feasible
    for candidate in search_report.candidates:
        if vmem.layer_groups_cross_fusion_breaks(
            candidate.layer_groups, expected_breaks
        ):
            assert not candidate.feasible
    assert search_report.best is not None
    assert not vmem.layer_groups_cross_fusion_breaks(
        search_report.best.layer_groups, expected_breaks
    )

    prime_ced_profile = make_profile(
        "prime-ced-break-search",
        num_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        ced_boundary=17,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
    )
    ced_search_report = advisor.search_layer_groups(
        prime_ced_profile,
        make_workload("prefill", batch=1, isl=4096, tp=8, dp=1, execution="ced"),
        tpu7x_chip,
    )
    ced_candidates = {
        candidate.layer_groups: candidate for candidate in ced_search_report.candidates
    }
    assert (17, 23) in ced_candidates
    assert ced_candidates[(17, 23)].feasible
    assert ced_search_report.best is not None
    assert ced_search_report.best.layer_groups == (17, 23)


def test_ple_multi_layer_replicated_proj_and_pp_stage_table_placement() -> None:
    """Verify multi-layer PLE, Engram projections, replicated TP, and PP staging."""
    ple_layers_count = 3
    hidden_size = 2560
    ple_embed_dim = 1024
    ple_conv_kernel = 4
    hc_streams = 4
    ple_hf_config = make_hf_config(
        "dense",
        num_layers=12,
        hidden_size=hidden_size,
        text_overrides={
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "hc_count": hc_streams,
            "hc_lowrank": 320,
            "ple_layer_ids": [2, 6, 10],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": ple_conv_kernel,
            "ngram_vocab_size_base": 20_000_000,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
        },
    )
    ple_hf_profile = models.parse_hf_config_profile(ple_hf_config, name="multi-ple-hf")
    ple_table = ple_hf_profile.host_tables[0]
    ngram_size = 3
    int32_token_bytes = 4
    # Conv window: (kernel - 1) * ngram_size vectors of hidden_size * streams
    # in BF16, plus (ngram_size - 1) int32 context token IDs per PLE layer.
    expected_ple_state_bytes = ple_layers_count * (
        (ple_conv_kernel - 1)
        * ngram_size
        * hidden_size
        * hc_streams
        * constants.BF16_BYTES
        + (ngram_size - 1) * int32_token_bytes
    )
    expected_ple_proj_params = (
        ple_layers_count * (hc_streams + 1) * hidden_size * ple_embed_dim
    )
    expected_ple_h2d_bytes = float(ple_layers_count * ple_embed_dim)
    assert ple_table.layers == (1, 5, 9)
    assert ple_table.state_bytes_per_request == expected_ple_state_bytes
    assert ple_table.dense_proj_params == expected_ple_proj_params
    assert ple_table.h2d_bytes_per_token == pytest.approx(expected_ple_h2d_bytes)

    engram_orders = 3
    engram_heads = 8
    engram_dim = 256
    engram_hc_mult = 4
    engram_hidden = 5120
    engram_layer_ids = [1, 14]
    engram_hf_config = make_hf_config(
        "dense",
        num_layers=20,
        hidden_size=engram_hidden,
        text_overrides={
            "model_type": "glm_moe_dsa",
            "intermediate_size": 12288,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hc_mult": engram_hc_mult,
            "hc_sinkhorn_iters": 20,
            "engram_layer_ids": engram_layer_ids,
            "engram_num_embeddings": [1000, 1000],
            "engram_max_ngram_size": engram_orders + 1,
            "engram_n_heads": engram_heads,
            "engram_head_dim": engram_dim,
        },
    )
    engram_hf_profile = models.parse_hf_config_profile(
        engram_hf_config, name="engram-dense-proj-hf"
    )
    expected_engram_proj_params = (
        engram_orders * engram_heads * engram_dim * (engram_hc_mult + 1) * engram_hidden
    )
    assert len(engram_hf_profile.host_tables) == len(engram_layer_ids)
    for engram_table in engram_hf_profile.host_tables:
        assert engram_table.dense_proj_params == expected_engram_proj_params


def test_pp_stage_table_placement() -> None:
    """Verify PLE projection stays replicated on TP and PP stages prorate tables."""
    tpu7x_chip = make_chip()
    replicated_proj_params = 50_000_000
    base_no_table_profile = make_profile(
        "pp-stage-base",
        num_layers=40,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=0,
    )
    replicated_ple_table = build_engram_host_table(
        name="ple",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=0,
        dense_proj_params=replicated_proj_params,
        replicated_projection=True,
    )
    replicated_ple_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(replicated_ple_table,))
    )
    tp8_workload = make_workload("decode", batch=8, tp=8, context=1024)
    weight_gb_with_ple = scope_map(
        advisor.evaluate_scopes(replicated_ple_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    weight_gb_without_ple = scope_map(
        advisor.evaluate_scopes(base_no_table_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    # Two rounded 4-decimal step_weight_gb values enter the subtraction below.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    expected_replicated_weight_gb = (
        replicated_proj_params * constants.BF16_BYTES
    ) / BYTES_PER_GB
    assert weight_gb_with_ple - weight_gb_without_ple == pytest.approx(
        expected_replicated_weight_gb, abs=step_weight_gb_rounding_bound
    )

    stage_zero_table = build_engram_host_table(
        name="engram_l1",
        layers=(1,),
        table_bytes_total=80_000_000_000,
        h2d_bytes_per_token=8000.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=1_000_000,
    )
    stage_one_table = replace(stage_zero_table, name="engram_l14", layers=(14,))
    pp4_single_stage_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(stage_zero_table,))
    )
    pp4_two_stage_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(stage_zero_table, stage_one_table))
    )
    pp4_workload = make_workload("decode", batch=1, tp=1, dp=1, pp=4, context=1)
    # Two rounded hbm_used_gb values enter (2 * 0.5 * 10^-ROUND_GB_DECIMALS).
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert advisor.advise(
        pp4_two_stage_profile, pp4_workload, tpu7x_chip
    ).hbm_used_gb == pytest.approx(
        advisor.advise(pp4_single_stage_profile, pp4_workload, tpu7x_chip).hbm_used_gb,
        abs=gb_rounding_bound,
    )

    prorated_table_bytes = 30_000_000_000
    prorated_state_bytes = 3_000_000
    prorated_h2d_bytes = 9000.0
    multi_stage_ple_hbm = build_engram_host_table(
        name="ple",
        layers=(1, 3, 12),
        table_bytes_total=prorated_table_bytes,
        h2d_bytes_per_token=prorated_h2d_bytes,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=prorated_state_bytes,
    )
    prorated_hbm_profile = models.finalize_model_profile(
        replace(base_no_table_profile, host_tables=(multi_stage_ple_hbm,))
    )
    peak_stage_fraction = 2.0 / 3.0
    prorated_hbm_delta_gb = (
        advisor.advise(prorated_hbm_profile, pp4_workload, tpu7x_chip).hbm_used_gb
        - advisor.advise(base_no_table_profile, pp4_workload, tpu7x_chip).hbm_used_gb
    )
    expected_prorated_gb = (
        peak_stage_fraction * (prorated_table_bytes + prorated_state_bytes)
    ) / BYTES_PER_GB
    assert prorated_hbm_delta_gb == pytest.approx(
        expected_prorated_gb, abs=gb_rounding_bound
    )

    pcie_only_chip = make_chip(
        "io_only",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
    )
    prorated_offload_profile = models.finalize_model_profile(
        replace(
            base_no_table_profile,
            host_tables=(replace(multi_stage_ple_hbm, hbm_resident=False),),
        )
    )
    expected_prorated_h2d_us = round(
        (
            (peak_stage_fraction * prorated_h2d_bytes)
            / tpu7x_chip.pcie_h2d_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    prorated_per_op = scope_map(
        advisor.evaluate_scopes(
            prorated_offload_profile,
            replace(pp4_workload, dispatch_regime="zero_floor"),
            pcie_only_chip,
        )
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert prorated_per_op.binding_unit == "pcie"
    assert prorated_per_op.step_bound_us == pytest.approx(
        expected_prorated_h2d_us, abs=us_rounding_bound
    )


@pytest.mark.parametrize(
    ("build_invalid_spec", "expected_error_pattern"),
    [
        pytest.param(
            lambda: build_engram_host_table(
                name="",
                layers=(1,),
                table_bytes_total=1024,
                h2d_bytes_per_token=64.0,
            ),
            r"HostTableBreakSpec\.name must be non-empty",
            id="host_table-empty_name",
        ),
        pytest.param(
            lambda: build_engram_host_table(
                name="ple",
                layers=(1,),
                table_bytes_total=-1,
                h2d_bytes_per_token=64.0,
            ),
            r"HostTableBreakSpec\.table_bytes_total must be >= 0",
            id="host_table-bytes_neg1",
        ),
    ],
)
def test_host_table_spec_post_init_rejects_invalid_fields(
    build_invalid_spec: Callable[[], object],
    expected_error_pattern: str,
) -> None:
    """Verify HostTableBreakSpec rejects empty names and negative byte counts."""
    with pytest.raises(errors.MegakernelConfigError, match=expected_error_pattern):
        build_invalid_spec()


def test_unknown_host_table_override_and_cli_help() -> None:
    """Verify unknown host-table overrides fail validation and CLI help lists flag."""
    known_table_profile = make_profile(
        "unknown-table-guard",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        host_tables=(
            build_engram_host_table(
                name="ple",
                layers=(1,),
                table_bytes_total=1024,
                h2d_bytes_per_token=64.0,
                hbm_resident=True,
            ),
        ),
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"Unknown host table override\(s\): nonexistent_table",
    ):
        vmem.validate_advise_inputs(
            known_table_profile,
            make_workload(
                "decode",
                batch=8,
                tp=8,
                host_table_hbm_overrides=(("nonexistent_table", True),),
            ),
        )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"Unknown host table override\(s\): nonexistent_table",
    ):
        cli.main(
            [
                "--model",
                "qwen3.5-397b",
                "--host-table-hbm",
                "nonexistent_table=true",
                "--json",
            ]
        )

    main_options_help = " ".join(
        cli.build_parser().format_help().partition("\noptions:\n")[2].split()
    )
    assert (
        "--host-table-hbm HOST_TABLE_HBM "
        "Override host-table HBM residency as <table_name>=hbm|cpu; pass repeatedly"
        in main_options_help
    )


def _assert_ced_break_alignment(
    chip_spec: specs.ChipSpec,
    expected_reason: str,
) -> None:
    """Verify aligned vs split CED boundaries against explicit layer_groups."""
    ced_aligned_profile = make_profile(
        "custom-ced-break-aligned",
        num_layers=40,
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
        weight_dtype="fp8",
        kv_dtype="fp8",
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=64,
            window_bytes_per_token=1024.0,
            select_tokens=64,
        ),
    )
    ced_pipeline_workload = make_workload(
        "prefill",
        batch=1,
        isl=256,
        chunk_size=256,
        tp=1,
        pp=2,
        layout_execution="ced",
        dispatch_regime="zero_floor",
    )
    ced_aligned_scopes = scope_map(
        advisor.evaluate_scopes(ced_aligned_profile, ced_pipeline_workload, chip_spec)
    )
    assert ced_aligned_scopes["layer_group"].feasible is True
    _, ced_aligned_blockers = vmem.evaluate_core_legality(
        "layer_group",
        ced_aligned_profile,
        ced_pipeline_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=256, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" not in ced_aligned_blockers

    ced_split_profile = replace(ced_aligned_profile, ced_boundary=17)
    assert vmem.active_layer_groups(ced_split_profile, ced_pipeline_workload)[0] == (
        17,
        3,
        20,
    )
    assert (
        scope_map(
            advisor.evaluate_scopes(ced_split_profile, ced_pipeline_workload, chip_spec)
        )["layer_group"].feasible
        is True
    )

    ced_crossing_workload = replace(ced_pipeline_workload, layer_groups=(20, 20))
    ced_crossing_scopes = scope_map(
        advisor.evaluate_scopes(ced_split_profile, ced_crossing_workload, chip_spec)
    )
    assert ced_crossing_scopes["layer_group"].feasible is False
    assert ced_crossing_scopes["layer_group"].reason == expected_reason
    _, ced_crossing_blockers = vmem.evaluate_core_legality(
        "layer_group",
        ced_split_profile,
        ced_crossing_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=256, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in ced_crossing_blockers


def test_segment_layers_and_pp_partitions_reject_crossing_fusion_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject segment_layers and PP partitions crossing host-table or CED breaks."""
    chip_spec = make_chip()
    expected_reason = "Layer groups cross active host-table or CED fusion break"
    host_break_profile = make_profile(
        "custom-segment-break-test",
        num_layers=20,
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
        weight_dtype="fp8",
        kv_dtype="fp8",
        host_tables=(
            build_engram_host_table(
                name="host_embedding",
                layers=(1, 14),
                table_bytes_total=1024 * 1024,
                h2d_bytes_per_token=64.0,
                hbm_resident=False,
            ),
        ),
    )
    segment_crossing_workload = make_workload(
        "decode",
        batch=4,
        tp=1,
        segment_layers=10,
        dispatch_regime="zero_floor",
    )
    segment_scopes = scope_map(
        advisor.evaluate_scopes(
            host_break_profile, segment_crossing_workload, chip_spec
        )
    )
    assert segment_scopes["layer_group"].feasible is False
    assert segment_scopes["layer_group"].reason == expected_reason
    _, segment_blockers = vmem.evaluate_core_legality(
        "layer_group",
        host_break_profile,
        segment_crossing_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in segment_blockers

    pipeline_auto_workload = make_workload(
        "decode",
        batch=4,
        tp=1,
        pp=4,
        dispatch_regime="zero_floor",
    )
    auto_groups, is_break_active = vmem.active_layer_groups(
        host_break_profile, pipeline_auto_workload
    )
    assert auto_groups == (1, 4, 5, 4, 1, 5)
    assert is_break_active is True
    pipeline_auto_scopes = scope_map(
        advisor.evaluate_scopes(host_break_profile, pipeline_auto_workload, chip_spec)
    )
    assert pipeline_auto_scopes["layer_group"].feasible is True

    pipeline_crossing_workload = replace(
        pipeline_auto_workload, layer_groups=(5, 5, 5, 5)
    )
    pipeline_scopes = scope_map(
        advisor.evaluate_scopes(
            host_break_profile, pipeline_crossing_workload, chip_spec
        )
    )
    assert pipeline_scopes["layer_group"].feasible is False
    assert pipeline_scopes["layer_group"].reason == expected_reason
    _, pipeline_blockers = vmem.evaluate_core_legality(
        "layer_group",
        host_break_profile,
        pipeline_crossing_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" in pipeline_blockers

    aligned_profile = make_profile(
        "custom-segment-aligned-test",
        num_layers=30,
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
        weight_dtype="fp8",
        kv_dtype="fp8",
        host_tables=(
            build_engram_host_table(
                name="host_embedding",
                layers=(10, 20),
                table_bytes_total=1024 * 1024,
                h2d_bytes_per_token=64.0,
                hbm_resident=False,
            ),
        ),
    )
    aligned_segment_workload = make_workload(
        "decode",
        batch=4,
        tp=1,
        segment_layers=10,
        dispatch_regime="zero_floor",
    )
    aligned_scopes = scope_map(
        advisor.evaluate_scopes(aligned_profile, aligned_segment_workload, chip_spec)
    )
    assert aligned_scopes["layer_group"].feasible is True
    _, aligned_blockers = vmem.evaluate_core_legality(
        "layer_group",
        aligned_profile,
        aligned_segment_workload,
        chip_spec,
        vmem.CoreLegalityContext(active_tokens=4, eff_tp=1, ep_dp=1),
    )
    assert "fusion_break" not in aligned_blockers
    _assert_ced_break_alignment(chip_spec, expected_reason)

    kimi_preset = models.DEPLOYMENT_PRESETS["kimi-k3"]
    synthetic_decode_groups = (30, 30)
    synthetic_saturation_groups = (20, 20, 20)
    assert kimi_preset.saturation is not None
    synthetic_partition_preset = replace(
        kimi_preset,
        decode=replace(kimi_preset.decode, layer_groups=synthetic_decode_groups),
        saturation=replace(
            kimi_preset.saturation, layer_groups=synthetic_saturation_groups
        ),
    )
    monkeypatch.setitem(
        verdict.DEPLOYMENT_PRESETS,
        "synthetic-partition-preset",
        synthetic_partition_preset,
    )
    assert (
        verdict.preset_layer_groups("kimi-k3", make_workload("prefill", dp=1))
        == kimi_preset.prefill.layer_groups
    )
    assert (
        verdict.preset_layer_groups(
            "synthetic-partition-preset", make_workload("decode", dp=1)
        )
        == synthetic_decode_groups
    )
    assert (
        verdict.preset_layer_groups(
            "synthetic-partition-preset", make_workload("decode", dp=4)
        )
        == synthetic_saturation_groups
    )
    assert verdict.preset_layer_groups(
        "kimi-k3", make_workload("decode", layer_groups=(4, 4))
    ) == (4, 4)
    assert verdict.preset_layer_groups("unknown-model", make_workload("decode")) == ()


def _assert_pp_stage_split_peaks(
    overlap_profile: models.ModelProfile,
    decode_pp_workload: specs.WorkloadSpec,
    chip_spec: specs.ChipSpec,
    base_stage_attn_params: int,
    stage1_kv_bytes: float,
) -> None:
    """Verify split HBM-peak vs I/O-peak PP stages bind table projection params."""
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    hbm_used_half_unit_gb = 0.5 * 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    step_weight_gb_decimals = 4
    base_stage_weight_bytes = base_stage_attn_params * float(constants.BF16_BYTES)
    effective_context = decode_pp_workload.isl + decode_pp_workload.osl // 2
    stage0_table_bytes = 20_000_000_000
    stage0_projection_count = 100_000_000
    stage1_projection_count = 2_000_000_000
    split_peak_profile = models.finalize_model_profile(
        replace(
            overlap_profile,
            name="host-table-split-peaks-pp",
            host_tables=(
                build_engram_host_table(
                    name="stage0_large_hbm",
                    layers=(0,),
                    table_bytes_total=stage0_table_bytes,
                    h2d_bytes_per_token=0.0,
                    hbm_resident=True,
                    dense_proj_params=stage0_projection_count,
                ),
                build_engram_host_table(
                    name="stage1_offloaded_projection",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=120e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                    dense_proj_params=stage1_projection_count,
                ),
            ),
        )
    )
    split_peak_zero_stage0_profile = models.finalize_model_profile(
        replace(
            split_peak_profile,
            name="host-table-split-peaks-pp-zero-stage0-projection",
            host_tables=(
                replace(split_peak_profile.host_tables[0], dense_proj_params=0),
                split_peak_profile.host_tables[1],
            ),
        )
    )
    split_scopes = scope_map(
        advisor.evaluate_scopes(split_peak_profile, decode_pp_workload, chip_spec)
    )
    split_report = advisor.advise(split_peak_profile, decode_pp_workload, chip_spec)
    split_zero_stage0_report = advisor.advise(
        split_peak_zero_stage0_profile, decode_pp_workload, chip_spec
    )
    expected_step_weight_gb = round(
        (
            base_stage_weight_bytes
            + stage1_projection_count * float(constants.BF16_BYTES)
        )
        / BYTES_PER_GB,
        step_weight_gb_decimals,
    )
    stage0_projection_bytes = stage0_projection_count * float(constants.BF16_BYTES)
    expected_hbm_used_gb = (
        base_stage_weight_bytes
        + stage1_kv_bytes
        + stage0_table_bytes
        + stage0_projection_bytes
    ) / BYTES_PER_GB
    # Each attention token does QK and PV matmuls (2x), each 2*context*Q_dim FLOPs.
    attention_matmul_directions = 2
    stage1_dense_flops = (
        2.0 * (base_stage_attn_params + stage1_projection_count)
        + 2.0
        * effective_context
        * attention_matmul_directions
        * overlap_profile.num_attention_heads
        * overlap_profile.head_dim
    )
    expected_compute_us = round(
        (stage1_dense_flops / chip_spec.peak_flops("bf16", "bf16")) * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    assert split_scopes["per_op"].step_weight_gb == pytest.approx(
        expected_step_weight_gb, abs=step_weight_gb_rounding_bound
    )
    assert split_scopes["per_op"].compute_us == pytest.approx(
        expected_compute_us, abs=us_rounding_bound
    )
    assert split_report.hbm_used_gb == pytest.approx(
        expected_hbm_used_gb, abs=hbm_used_half_unit_gb
    )
    # Two rounded hbm_used_gb terms enter the subtraction.
    assert (
        split_report.hbm_used_gb - split_zero_stage0_report.hbm_used_gb
    ) == pytest.approx(
        stage0_projection_bytes / BYTES_PER_GB, abs=2.0 * hbm_used_half_unit_gb
    )


def test_host_table_pp_stage_ranking_uses_io_overlap_and_bottleneck_stage_proj() -> (
    None
):
    """Rank PP I/O stages by concurrent max and bind table params to each peak stage."""
    chip_spec = make_chip()
    hidden_size = 256
    attention_heads = 4
    kv_heads = 2
    head_dimension = 64
    num_layers = 2
    pipeline_stages = 2
    # Two rounded microsecond values enter: advisor estimate and rounded expected.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    stage0_h2d_us = 100.0

    overlap_profile = make_profile(
        "host-table-overlap-pp",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="fp8",
        host_tables=(
            build_engram_host_table(
                name="stage0_h2d",
                layers=(0,),
                table_bytes_total=0,
                h2d_bytes_per_token=stage0_h2d_us
                * 1e-6
                * chip_spec.pcie_h2d_bw_bytes_per_s,
                hbm_resident=False,
            ),
            build_engram_host_table(
                name="stage1_h2d",
                layers=(1,),
                table_bytes_total=0,
                h2d_bytes_per_token=70e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                hbm_resident=False,
            ),
            build_engram_host_table(
                name="stage1_hbm",
                layers=(1,),
                table_bytes_total=0,
                h2d_bytes_per_token=70e-6 * chip_spec.hbm_bw_bytes_per_s,
                hbm_resident=True,
            ),
        ),
    )
    decode_pp_workload = make_workload(
        "decode",
        batch=1,
        isl=1,
        osl=2,
        tp=1,
        pp=pipeline_stages,
        dispatch_regime="zero_floor",
    )
    overlap_scopes = scope_map(
        advisor.evaluate_scopes(overlap_profile, decode_pp_workload, chip_spec)
    )
    assert overlap_scopes["per_op"].binding_unit == "pcie"
    assert overlap_scopes["per_op"].hbm_us < 1.0
    assert (
        overlap_scopes["per_op"].step_bound_us - overlap_scopes["per_op"].comm_us
    ) == pytest.approx(stage0_h2d_us, abs=0.2)

    projection_tips_io_profile = models.finalize_model_profile(
        replace(
            overlap_profile,
            name="host-table-projection-tips-io-pp",
            host_tables=(
                build_engram_host_table(
                    name="stage0_h2d",
                    layers=(0,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=50e-6 * chip_spec.pcie_h2d_bw_bytes_per_s,
                    hbm_resident=False,
                    dense_proj_params=0,
                ),
                build_engram_host_table(
                    name="stage1_hbm_plus_projection",
                    layers=(1,),
                    table_bytes_total=0,
                    h2d_bytes_per_token=40e-6 * chip_spec.hbm_bw_bytes_per_s,
                    hbm_resident=True,
                    dense_proj_params=round(
                        (60e-6 * chip_spec.hbm_bw_bytes_per_s) / constants.BF16_BYTES
                    ),
                ),
            ),
        )
    )
    projection_tips_scopes = scope_map(
        advisor.evaluate_scopes(
            projection_tips_io_profile, decode_pp_workload, chip_spec
        )
    )
    layers_per_stage = num_layers // pipeline_stages
    residual_streams = 1
    # Decode with isl=1 and osl=2 gives effective context = isl + osl // 2 = 2.
    effective_context = decode_pp_workload.isl + decode_pp_workload.osl // 2
    kv_tensors_per_head = 2
    # In per_op scope each residual stream reads and writes twice per layer (4x).
    per_op_activation_passes_per_layer = 4
    base_stage_attn_params = (
        2 * (attention_heads * head_dimension + kv_heads * head_dimension) * hidden_size
    )
    base_stage_weight_bytes = base_stage_attn_params * float(constants.BF16_BYTES)
    stage1_projection_params = round(
        (60e-6 * chip_spec.hbm_bw_bytes_per_s) / constants.BF16_BYTES
    )
    stage1_projection_bytes = stage1_projection_params * float(constants.BF16_BYTES)
    per_op_activation_bytes = (
        per_op_activation_passes_per_layer
        * residual_streams
        * layers_per_stage
        * hidden_size
        * float(constants.BF16_BYTES)
    )
    stage1_kv_bytes = (
        kv_tensors_per_head
        * kv_heads
        * head_dimension
        * float(constants.DTYPE_BYTES["fp8"])
        * effective_context
    )
    stage1_read_bytes = 40e-6 * chip_spec.hbm_bw_bytes_per_s
    expected_stage1_hbm_us = round(
        (
            (
                base_stage_weight_bytes
                + stage1_projection_bytes
                + stage1_kv_bytes
                + stage1_read_bytes
                + per_op_activation_bytes
            )
            / chip_spec.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    assert projection_tips_scopes["per_op"].hbm_us == pytest.approx(
        expected_stage1_hbm_us, abs=us_rounding_bound
    )
    _assert_pp_stage_split_peaks(
        overlap_profile,
        decode_pp_workload,
        chip_spec,
        base_stage_attn_params,
        stage1_kv_bytes,
    )


def test_hf_and_preset_parsers_set_replicated_projection_on_ple_tables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify HF sets replicated_projection on PLE and preset parser validates bool."""
    tpu7x_chip = make_chip()
    hidden_size = 4096
    ple_embed_dim = 2048
    hyper_connection_streams = 4
    hf_ple_config = make_hf_config(
        "dense",
        num_layers=4,
        hidden_size=hidden_size,
        text_overrides={
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 0,
            "hc_count": hyper_connection_streams,
            "hc_lowrank": 64,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 0,
        },
    )
    hf_profile = models.parse_hf_config_profile(
        hf_ple_config, name="hf-ple-replicated-proj"
    )
    assert len(hf_profile.host_tables) == 1
    assert hf_profile.host_tables[0].name == "ple"
    assert hf_profile.host_tables[0].replicated_projection is True

    hf_without_ple = models.finalize_model_profile(replace(hf_profile, host_tables=()))
    tp8_workload = make_workload("decode", batch=8, tp=8, context=1024)
    weight_with_ple_gb = scope_map(
        advisor.evaluate_scopes(hf_profile, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    weight_without_ple_gb = scope_map(
        advisor.evaluate_scopes(hf_without_ple, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_ple_proj_params = (
        1 * (hyper_connection_streams + 1) * hidden_size * ple_embed_dim
    )
    # ScopeEstimate.step_weight_gb rounds weight totals to 4 decimal places; two
    # rounded values enter the subtraction below.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    expected_replicated_weight_gb = (
        expected_ple_proj_params * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (weight_with_ple_gb - weight_without_ple_gb) == pytest.approx(
        expected_replicated_weight_gb, abs=step_weight_gb_rounding_bound
    )

    dense_proj_params = expected_ple_proj_params
    base_preset_table: dict[str, object] = {
        "name": "ple",
        "layers": [1],
        "table_bytes_total": 0,
        "h2d_bytes_per_token": 0.0,
        "hbm_resident": True,
        "shard_axis": "tp",
        "state_bytes_per_request": 0,
        "dense_proj_params": dense_proj_params,
    }
    base_preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": hidden_size,
        "num_attention_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 0,
        "weight_dtype": "bf16",
        "dtype_basis": "config",
    }
    presets_payload = {
        "presets": {
            "preset-default-sharded": {
                **base_preset_entry,
                "host_tables": [dict(base_preset_table)],
            },
            "preset-explicit-replicated": {
                **base_preset_entry,
                "host_tables": [{**base_preset_table, "replicated_projection": True}],
            },
        },
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(presets_payload), encoding="utf-8")
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    loaded_presets, _, _, _ = models.load_model_presets()

    sharded_preset = loaded_presets["preset-default-sharded"]
    replicated_preset = loaded_presets["preset-explicit-replicated"]
    assert sharded_preset.host_tables[0].replicated_projection is False
    assert replicated_preset.host_tables[0].replicated_projection is True

    sharded_weight_gb = scope_map(
        advisor.evaluate_scopes(sharded_preset, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    replicated_weight_gb = scope_map(
        advisor.evaluate_scopes(replicated_preset, tp8_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_sharding_delta_gb = (
        (dense_proj_params - math.ceil(dense_proj_params / tp8_workload.tp))
        * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (replicated_weight_gb - sharded_weight_gb) == pytest.approx(
        expected_sharding_delta_gb, abs=step_weight_gb_rounding_bound
    )

    invalid_payload = {
        "presets": {
            "preset-invalid-flag": {
                **base_preset_entry,
                "host_tables": [{**base_preset_table, "replicated_projection": "true"}],
            }
        },
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(invalid_payload), encoding="utf-8")
    with pytest.raises(
        errors.MegakernelConfigError,
        match=re.escape("host_tables[0].replicated_projection"),
    ):
        models.load_model_presets()


def test_host_table_replicated_projection_controls_tp_sharding_and_validation() -> None:
    """Gate TP sharding on replicated_projection and validate its boolean field."""
    tpu7x_chip = make_chip()
    tensor_parallel = 8
    projection_params = 80_000_000
    base_profile = make_profile(
        "replicated-projection-flag-test",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="fp8",
    )
    tp_workload = make_workload("decode", batch=8, tp=tensor_parallel, context=512)
    base_weight_gb = scope_map(
        advisor.evaluate_scopes(base_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    # Two rounded 4-decimal step_weight_gb values enter each subtraction.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB

    custom_replicated_table = build_engram_host_table(
        name="custom_table",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        shard_axis="tp",
        dense_proj_params=projection_params,
        replicated_projection=True,
    )
    custom_replicated_profile = models.finalize_model_profile(
        replace(base_profile, host_tables=(custom_replicated_table,))
    )
    custom_replicated_weight_gb = scope_map(
        advisor.evaluate_scopes(custom_replicated_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_unsharded_gb = (
        projection_params * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (custom_replicated_weight_gb - base_weight_gb) == pytest.approx(
        expected_unsharded_gb, abs=step_weight_gb_rounding_bound
    )

    ple_sharded_table = build_engram_host_table(
        name="ple",
        layers=(1,),
        table_bytes_total=0,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        shard_axis="tp",
        dense_proj_params=projection_params,
        replicated_projection=False,
    )
    ple_sharded_profile = models.finalize_model_profile(
        replace(base_profile, host_tables=(ple_sharded_table,))
    )
    ple_sharded_weight_gb = scope_map(
        advisor.evaluate_scopes(ple_sharded_profile, tp_workload, tpu7x_chip)
    )["per_op"].step_weight_gb
    expected_sharded_gb = (
        math.ceil(projection_params / tensor_parallel) * float(constants.BF16_BYTES)
    ) / BYTES_PER_GB
    assert (ple_sharded_weight_gb - base_weight_gb) == pytest.approx(
        expected_sharded_gb, abs=step_weight_gb_rounding_bound
    )

    for invalid_flag in ("true", 1):
        with pytest.raises(
            errors.MegakernelConfigError,
            match=re.escape("HostTableBreakSpec.replicated_projection"),
        ):
            build_engram_host_table(
                name="custom_table",
                layers=(1,),
                table_bytes_total=0,
                h2d_bytes_per_token=0.0,
                shard_axis="tp",
                replicated_projection=cast("bool", invalid_flag),
            )


def test_host_table_pp_stage_ranking_includes_base_stage_hbm() -> None:
    """Rank PP I/O stages using non-table base stage HBM bytes alongside table I/O."""
    hbm_io_chip = make_chip(
        "hbm",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
    )
    num_layers = 4
    pipeline_stages = 2
    layers_per_stage = num_layers // pipeline_stages
    hidden_size = 4096
    intermediate_size = 16384
    attention_heads = 32
    kv_heads = 8
    head_dimension = 128

    stage_a_read_bytes = 60e-6 * hbm_io_chip.hbm_bw_bytes_per_s
    stage_b_h2d_bytes = 120e-6 * hbm_io_chip.pcie_h2d_bw_bytes_per_s
    profile = make_profile(
        "host-table-base-hbm-flips-stage",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=intermediate_size,
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="fp8",
        host_tables=(
            build_engram_host_table(
                name="stage_a_hbm_read",
                layers=(0,),
                table_bytes_total=0,
                h2d_bytes_per_token=stage_a_read_bytes,
                hbm_resident=True,
                shard_axis="tp",
            ),
            build_engram_host_table(
                name="stage_b_h2d_only",
                layers=(2,),
                table_bytes_total=0,
                h2d_bytes_per_token=stage_b_h2d_bytes,
                hbm_resident=False,
                shard_axis="tp",
            ),
        ),
    )
    workload = make_workload(
        "decode",
        batch=1,
        isl=1,
        osl=2,
        tp=1,
        pp=pipeline_stages,
        dispatch_regime="zero_floor",
    )
    scopes = scope_map(advisor.evaluate_scopes(profile, workload, hbm_io_chip))

    attn_params_per_layer = (
        2 * (attention_heads * head_dimension + kv_heads * head_dimension) * hidden_size
    )
    ffn_params_per_layer = 3 * hidden_size * intermediate_size
    base_stage_weight_bytes = (
        layers_per_stage
        * (attn_params_per_layer + ffn_params_per_layer)
        * float(constants.BF16_BYTES)
    )
    effective_context = workload.isl + workload.osl // 2
    kv_tensors_per_head = 2
    base_stage_kv_read_bytes = (
        layers_per_stage
        * kv_tensors_per_head
        * kv_heads
        * head_dimension
        * float(constants.DTYPE_BYTES["fp8"])
        * effective_context
    )
    # In per_op scope each residual stream reads/writes 4x per layer.
    per_op_activation_bytes = (
        4.0 * layers_per_stage * hidden_size * float(constants.BF16_BYTES)
    )
    expected_stage_a_step_bound_us = round(
        (
            (
                base_stage_weight_bytes
                + base_stage_kv_read_bytes
                + stage_a_read_bytes
                + per_op_activation_bytes
            )
            / hbm_io_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    # Two rounded microsecond values enter: advisor step_bound_us and rounded expected.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert scopes["per_op"].step_bound_us == pytest.approx(
        expected_stage_a_step_bound_us, abs=us_rounding_bound
    )


def test_host_table_state_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P/D handoff state wire bytes include linear and host-table state."""
    tpu7x_chip = make_chip()
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    bytes_per_mb = 1_000_000.0
    ple_state_bytes = 250_000
    base_state_profile = make_profile(
        "handoff-state-base",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        num_linear_layers=4,
        num_attention_layers=4,
        linear_key_heads=8,
        linear_value_heads=16,
        linear_key_dim=128,
        linear_value_dim=128,
        linear_conv_kernel=4,
        state_dtype="bf16",
    )
    ple_state_table = build_engram_host_table(
        name="ple",
        layers=(2,),
        table_bytes_total=1024 * 1024,
        h2d_bytes_per_token=2560.0,
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=ple_state_bytes,
        dense_proj_params=1024,
        replicated_projection=True,
    )
    table_state_profile = models.finalize_model_profile(
        replace(
            base_state_profile,
            name="handoff-state-with-ple",
            host_tables=(ple_state_table,),
        )
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, base_state_profile.name, unit_preset
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, table_state_profile.name, unit_preset
    )
    z_dim = base_state_profile.linear_value_heads * base_state_profile.linear_value_dim
    qkv_linear = (
        2 * base_state_profile.linear_key_heads * base_state_profile.linear_key_dim
        + z_dim
    )
    linear_state_bytes = (
        base_state_profile.num_linear_layers
        * (
            z_dim * base_state_profile.linear_key_dim
            + qkv_linear * base_state_profile.linear_conv_kernel
        )
        * constants.DTYPE_BYTES["bf16"]
    )
    base_state_handoff = advisor.advise_regimes(
        base_state_profile, tpu7x_chip
    ).disagg_handoff
    table_state_handoff = advisor.advise_regimes(
        table_state_profile, tpu7x_chip
    ).disagg_handoff
    assert base_state_handoff is not None
    assert table_state_handoff is not None
    assert base_state_handoff.state_wire_mb == pytest.approx(
        linear_state_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_HANDOFF_MB
    )
    assert table_state_handoff.state_wire_mb == pytest.approx(
        (linear_state_bytes + ple_state_bytes) / bytes_per_mb,
        abs=ROUND_HALF_UNIT_HANDOFF_MB,
    )
    assert table_state_handoff.state_wire_mb > base_state_handoff.state_wire_mb


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": ["bad"]},
            id="kv_source-str_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [True]},
            id="kv_source-bool_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": "0,1"},
            id="kv_source-str",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": 3},
            id="kv_source-int",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": ["bad"]},
            id="index_source-str_elem",
        ),
        pytest.param(
            "compress_ratios",
            {"kv_source_layer_ids": [0], "compress_ratios": ["bad"]},
            id="compress_ratios-str_elem",
        ),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": ["bad"]},
            id="ple_layers-str_elem",
        ),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": [1.5]},
            id="ple_layers-float_elem",
        ),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": ["bad"]},
            id="engram_layers-str_elem",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1], "engram_num_embeddings": ["bad"]},
            id="engram_num_embeddings-str_elem",
        ),
        pytest.param(
            "kda_layers",
            {"linear_attn_config": {"kda_layers": "0,1"}},
            id="kda_layers-str",
        ),
        pytest.param(
            "kda_layers",
            {"linear_attn_config": {"kda_layers": 3}},
            id="kda_layers-int",
        ),
        pytest.param(
            "full_attn_layers",
            {"linear_attn_config": {"full_attn_layers": "0,1"}},
            id="full_attn_layers-str",
        ),
        pytest.param(
            "full_attn_layers",
            {"linear_attn_config": {"full_attn_layers": 3}},
            id="full_attn_layers-int",
        ),
    ],
)
def test_malformed_hf_layer_and_ratio_sequences_fail_instead_of_zeroing(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify malformed sparse and host-table integer sequences fail loudly."""
    config_mapping = make_hf_config("dense", text_overrides=extra_fields)
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-seq")


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [-1]},
            id="kv_source-negative",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS]},
            id="kv_source-oob",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [2, 2]},
            id="kv_source-duplicate",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [-1]},
            id="index_source-negative",
        ),
        pytest.param(
            "index_source_layer_ids",
            {
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS],
            },
            id="index_source-oob",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [3, 3]},
            id="index_source-duplicate",
        ),
        pytest.param("ple_layer_ids", {"ple_layer_ids": [0]}, id="ple-layer0"),
        pytest.param(
            "ple_layer_ids",
            {"ple_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS + 1]},
            id="ple-oob",
        ),
        pytest.param("ple_layer_ids", {"ple_layer_ids": [2, 2]}, id="ple-duplicate"),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": [-1], "engram_num_embeddings": [1000]},
            id="engram-negative",
        ),
        pytest.param(
            "engram_layer_ids",
            {
                "engram_layer_ids": [CSA_HOST_LAYER_TEST_LAYERS],
                "engram_num_embeddings": [1000],
            },
            id="engram-oob",
        ),
        pytest.param(
            "engram_layer_ids",
            {"engram_layer_ids": [1, 1], "engram_num_embeddings": [1000, 1000]},
            id="engram-duplicate",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3]},
            id="engram_num_embeddings-missing",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3], "engram_num_embeddings": [1000]},
            id="engram_num_embeddings-short",
        ),
        pytest.param(
            "engram_num_embeddings",
            {
                "engram_layer_ids": [1, 3],
                "engram_num_embeddings": [1000, 1000, 1000],
            },
            id="engram_num_embeddings-long",
        ),
        pytest.param(
            "engram_num_embeddings",
            {"engram_layer_ids": [1, 3], "engram_num_embeddings": [-5, 1000]},
            id="engram_num_embeddings-negative",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [-2, *([1] * (CSA_HOST_LAYER_TEST_LAYERS - 1))],
            },
            id="compress_ratios-negative",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [*([1] * CSA_HOST_LAYER_TEST_LAYERS), -1],
            },
            id="compress_ratios-trailing_neg",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [2] * (CSA_HOST_LAYER_TEST_LAYERS - 1),
            },
            id="compress_ratios-short",
        ),
    ],
)
def test_csa_and_host_layers_reject_out_of_bounds_duplicates_and_mismatch(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify CSA/host layer IDs reject out-of-bounds, duplicate, and short lists."""
    config_mapping = make_hf_config(
        "dense", num_layers=CSA_HOST_LAYER_TEST_LAYERS, text_overrides=extra_fields
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-layers")


@pytest.mark.parametrize(
    ("expected_field", "override_entry"),
    [
        pytest.param(
            "host_tables",
            {"host_tables": {"name": "ple"}},
            id="host_tables-dict",
        ),
        pytest.param(
            "host_tables", {"host_tables": ["ple"]}, id="host_tables-elem_str"
        ),
        pytest.param(
            "table_bytes_total",
            {"host_tables": [{"name": "ple"}]},
            id="host_tables-missing_bytes",
        ),
        pytest.param(
            "name",
            {"host_tables": [{"table_bytes_total": 1024}]},
            id="host_tables-missing_name",
        ),
        pytest.param(
            "host_tables[0].name",
            {"host_tables": [{"name": 123, "table_bytes_total": 1024}]},
            id="host_tables-non_str_name",
        ),
    ],
)
def test_preset_parsers_reject_invalid_host_tables(
    expected_field: str,
    override_entry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify host_tables preset sub-parser fails with MegakernelConfigError."""
    write_single_preset_json(tmp_path, override_entry)
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


@pytest.mark.parametrize(
    ("field_prefix", "bad_val", "message_suffix"),
    [
        pytest.param(
            field_prefix,
            bad_val,
            message_suffix,
            id=f"{field_prefix}-{val_label}",
        )
        for field_prefix in SPEC_NONNEG_TUPLE_BUILDERS
        for val_label, bad_val, message_suffix in (
            ("list", [0], r" must be a tuple of non-negative ints"),
            ("bool", (True,), r"\[0\] must be an integer"),
            ("float", (1.5,), r"\[0\] must be an integer"),
            ("neg", (-1,), r"\[0\] must be >= 0"),
        )
    ],
)
def test_spec_nonneg_int_tuple_fields_reject_non_tuples_bools_and_negatives(
    field_prefix: str,
    bad_val: object,
    message_suffix: str,
) -> None:
    """Verify spec layer-tuple fields reject non-tuples, non-ints, and negatives."""
    builder = SPEC_NONNEG_TUPLE_BUILDERS[field_prefix]
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"{re.escape(field_prefix)}{message_suffix}",
    ):
        builder(cast("tuple[int, ...]", bad_val))


def test_ple_state_bytes_tracks_dilated_conv_window_and_ngram_context() -> None:
    """Verify PLE state bytes track dilated conv history and int32 token context."""
    num_layers = 8
    hidden_size = 2560
    ple_embed_dim = 3072
    ple_conv_kernel_size = 4
    streams_single = 1
    streams_four = 4
    ngram_size_low = 2
    ngram_size_high = 4
    default_ngram_size = 3
    int32_token_bytes = 4

    def _ple_config(
        *,
        ngram_size: int | None,
        hc_count: int | None,
        dtype: str,
    ) -> dict[str, object]:
        """Build a synthetic HF config with one PLE layer and configurable n-gram."""
        text_overrides: dict[str, object] = {
            "dtype": dtype,
            "intermediate_size": 7680,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": ple_conv_kernel_size,
            "ngram_vocab_size_base": 0,
        }
        if ngram_size is not None:
            text_overrides["ngram_size"] = ngram_size
        if hc_count is not None:
            text_overrides["hc_count"] = hc_count
            text_overrides["hc_lowrank"] = 64
        return make_hf_config(
            "dense",
            num_layers=num_layers,
            hidden_size=hidden_size,
            text_overrides=text_overrides,
        )

    # 1 layer * ((4 - 1) * 2 * 2560 * 1 * 2 B + (2 - 1) * 4 B) = 30,724 B.
    expected_ngram2_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_low * hidden_size * streams_single * constants.BF16_BYTES + (
        ngram_size_low - 1
    ) * int32_token_bytes
    ngram2_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_low, hc_count=None, dtype="bfloat16"),
        name="ple-ngram2-one-stream",
    )
    assert (
        ngram2_profile.host_tables[0].state_bytes_per_request == expected_ngram2_bytes
    )

    # Scaling in ngram_size:
    # 1 layer * ((4 - 1) * 4 * 2560 * 1 * 2 B + (4 - 1) * 4 B) = 61,452 B.
    expected_ngram4_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_high * hidden_size * streams_single * constants.BF16_BYTES + (
        ngram_size_high - 1
    ) * int32_token_bytes
    ngram4_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_high, hc_count=None, dtype="bfloat16"),
        name="ple-ngram4-one-stream",
    )
    assert (
        ngram4_profile.host_tables[0].state_bytes_per_request == expected_ngram4_bytes
    )
    expected_ngram_delta = (ngram_size_high - ngram_size_low) * (
        (ple_conv_kernel_size - 1) * hidden_size * streams_single * constants.BF16_BYTES
        + int32_token_bytes
    )
    assert (
        ngram4_profile.host_tables[0].state_bytes_per_request
        - ngram2_profile.host_tables[0].state_bytes_per_request
        == expected_ngram_delta
    )

    # Omitted ngram_size defaults to 3; 4 streams -> 184,328 B.
    expected_default_ngram3_bytes = (
        ple_conv_kernel_size - 1
    ) * default_ngram_size * hidden_size * streams_four * constants.BF16_BYTES + (
        default_ngram_size - 1
    ) * int32_token_bytes
    default_ngram_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=None, hc_count=streams_four, dtype="bfloat16"),
        name="ple-default-ngram3",
    )
    assert (
        default_ngram_profile.host_tables[0].state_bytes_per_request
        == expected_default_ngram3_bytes
    )

    # float32 model dtype doubles conv window; int32 context stays 4 B -> 61,444 B.
    expected_fp32_ngram2_bytes = (
        ple_conv_kernel_size - 1
    ) * ngram_size_low * hidden_size * streams_single * constants.FP32_BYTES + (
        ngram_size_low - 1
    ) * int32_token_bytes
    fp32_ngram2_profile = models.parse_hf_config_profile(
        _ple_config(ngram_size=ngram_size_low, hc_count=None, dtype="float32"),
        name="ple-fp32-ngram2",
    )
    assert (
        fp32_ngram2_profile.host_tables[0].state_bytes_per_request
        == expected_fp32_ngram2_bytes
    )


def test_tailoring_guide_reports_reference_scope_core_support() -> None:
    """Verify tailoring_guide checks reference_scope.support instead of whole_step."""
    tp_ranks = 8
    tight_vmem_mib = 6.0
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = make_chip()
    tight_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=tp_ranks,
            base_workload=make_workload(vmem_budget_mib=tight_vmem_mib),
        ),
    )
    default_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=tp_ranks),
    )
    med_regime = next(
        entry for entry in tight_sweep.regimes if entry.label.startswith("Decode Med")
    )
    med_scopes = {str(scope["scope"]): scope for scope in med_regime.scopes}
    assert tight_sweep.vmem_reference_scope == "single_layer"
    assert med_scopes["whole_step"]["support"] == "within_core_limits"
    assert med_scopes["single_layer"]["support"] == "outside_core_limits"
    assert (
        "scope='single_layer' (currently outside_core_limits)"
        in (tight_sweep.tailoring_guide[0])
    )
    assert default_sweep.vmem_reference_scope == "whole_step"
    assert "scope='whole_step'" in default_sweep.tailoring_guide[0]
    assert "(currently outside_core_limits)" not in default_sweep.tailoring_guide[0]


def test_recommend_parallelism_plumbs_execution_table_overrides_and_kv_page_size() -> (
    None
):
    """Verify recommend_parallelism forwards execution, host-table HBM, and KV page."""
    tp_base = 8
    tp_doubled = 16
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    default_page_size = constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    table_profile, kv_profile = build_tp_flip_profiles()
    chip_spec = make_chip()
    usable_hbm_bytes = chip_spec.hbm_capacity_bytes * constants.HBM_UTILIZATION_CAP
    table_total_bytes = table_profile.host_tables[0].table_bytes_total
    assert (
        table_total_bytes / tp_base > usable_hbm_bytes > table_total_bytes / tp_doubled
    )

    baseline_table_rec = advisor.recommend_parallelism(table_profile, chip_spec)
    override_table_rec = advisor.recommend_parallelism(
        table_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
    )
    assert baseline_table_rec.tp == tp_base
    assert override_table_rec.tp == tp_doubled
    assert override_table_rec.execution == "ced"
    assert override_table_rec.host_table_hbm_overrides == (("engram_l1", True),)

    high_kv_tokens = constants.RECOMMEND_HIGH_BATCH * constants.RECOMMEND_HIGH_CTX
    kv_heads_total = kv_profile.num_attention_layers * kv_profile.num_kv_heads
    # Packed TurboQuant 4-bit slot (head_dim=128): 144 B at page=64, 192 B at page=16.
    default_slot = 144.0
    small_slot = 192.0
    assert (
        high_kv_tokens * kv_heads_total * small_slot / tp_base
        > usable_hbm_bytes
        > high_kv_tokens * kv_heads_total * default_slot / tp_base
    )
    default_kv_rec = advisor.recommend_parallelism(
        kv_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(kv_page_size=default_page_size),
    )
    small_page_kv_rec = advisor.recommend_parallelism(
        kv_profile,
        chip_spec,
        options=advisor.ParallelismSearchOptions(kv_page_size=small_page_size),
    )
    assert default_kv_rec.tp == tp_base
    assert small_page_kv_rec.tp == tp_doubled


def test_advise_regimes_and_cli_auto_tp_forward_execution_and_table_overrides(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify advise_regimes and CLI auto-TP pass execution, overrides, and page."""
    tp_base = 8
    tp_doubled = 16
    small_page_size = constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0]
    table_profile, kv_profile = build_tp_flip_profiles()
    chip_spec = make_chip()

    table_override_sweep = advisor.advise_regimes(
        table_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=make_workload(
                execution="ced",
                host_table_hbm_overrides=(("engram_l1", True),),
            ),
        ),
    )
    assert table_override_sweep.parallelism.tp == tp_doubled
    assert table_override_sweep.parallelism.execution == "ced"
    assert table_override_sweep.parallelism.host_table_hbm_overrides == (
        ("engram_l1", True),
    )

    kv_sweep = advisor.advise_regimes(
        kv_profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False,
            base_workload=make_workload(kv_page_size=small_page_size),
        ),
    )
    assert kv_sweep.parallelism.tp == tp_doubled

    monkeypatch.setitem(models.MODEL_PRESETS, table_profile.name, table_profile)
    monkeypatch.setitem(
        models.REGISTERED_MODEL_ALIASES, table_profile.name, table_profile.name
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS,
        table_profile.name,
        replace(
            regimes.DEPLOYMENT_PRESETS["qwen3.5-397b"],
            decode=advisor.ParallelLayout(tp=8, ep=8, spec_tokens=3),
        ),
    )
    ced_preset_sweep = advisor.advise_regimes(
        table_profile.name,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=make_workload(execution="ced")
        ),
    )
    assert ced_preset_sweep.parallelism.source == "deployment preset"
    assert ced_preset_sweep.parallelism.execution == "ced"
    assert (
        cli.main(
            [
                "--model",
                table_profile.name,
                "--phase",
                "prefill",
                "--execution",
                "ced",
                "--host-table-hbm",
                "engram_l1=cpu",
                "--json",
            ]
        )
        == 0
    )
    cpu_payload = json.loads(capsys.readouterr().out)
    assert (
        cli.main(
            [
                "--model",
                table_profile.name,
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
    hbm_payload = json.loads(capsys.readouterr().out)
    assert cpu_payload["hbm_fits"] is True
    assert hbm_payload["hbm_fits"] is True
    expected_cpu_report = advisor.advise(
        table_profile,
        make_workload(
            "prefill",
            tp=tp_base,
            ep=1,
            dp=1,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", False),),
        ),
        chip_spec,
    )
    expected_hbm_report = advisor.advise(
        table_profile,
        make_workload(
            "prefill",
            tp=tp_doubled,
            ep=1,
            dp=1,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
        ),
        chip_spec,
    )
    assert cpu_payload["hbm_used_gb"] == expected_cpu_report.hbm_used_gb
    assert hbm_payload["hbm_used_gb"] == expected_hbm_report.hbm_used_gb
    assert float(cpu_payload["scopes"][0]["step_weight_gb"]) > float(
        hbm_payload["scopes"][0]["step_weight_gb"]
    )


def _build_search_options_with_bad_field(
    field_name: str, bad_value: object
) -> regimes.ParallelismSearchOptions:
    """Construct `ParallelismSearchOptions` with one invalid field override."""
    if field_name == "execution":
        return regimes.ParallelismSearchOptions(
            execution=cast("constants.ExecutionMode", bad_value)
        )
    if field_name == "host_table_hbm_overrides":
        return regimes.ParallelismSearchOptions(
            host_table_hbm_overrides=cast("tuple[tuple[str, bool], ...]", bad_value)
        )
    return regimes.ParallelismSearchOptions(kv_page_size=cast("int", bad_value))


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("execution", "bogus", id="execution-bogus"),
        pytest.param("execution", 123, id="execution-int"),
        pytest.param(
            "host_table_hbm_overrides", [["engram_l1", True]], id="overrides-list"
        ),
        pytest.param(
            "host_table_hbm_overrides", (("engram_l1",),), id="overrides-short_pair"
        ),
        pytest.param(
            "host_table_hbm_overrides", (("", True),), id="overrides-empty_name"
        ),
        pytest.param(
            "host_table_hbm_overrides",
            (("engram_l1", "yes"),),
            id="overrides-non_bool",
        ),
        pytest.param("kv_page_size", 0, id="kv_page_size-zero"),
        pytest.param("kv_page_size", -1, id="kv_page_size-neg"),
        pytest.param("kv_page_size", True, id="kv_page_size-bool"),
        pytest.param("kv_page_size", 16.5, id="kv_page_size-float"),
    ],
)
def test_parallelism_search_options_rejects_invalid_override_fields(
    field_name: str,
    bad_value: object,
) -> None:
    """Verify ParallelismSearchOptions rejects invalid execution, tables, and page."""
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(field_name)):
        _build_search_options_with_bad_field(field_name, bad_value)


def _build_host_scalar_int_hf_config(
    field_name: str, field_value: object
) -> dict[str, object]:
    """Build an HF config mapping exercising one host-table scalar int field."""
    context_by_field: dict[str, dict[str, object]] = {
        "ple_embed_dim": {"ple_layer_ids": [1]},
        "ple_conv_kernel_size": {"ple_layer_ids": [1]},
        "ngram_size": {"ple_layer_ids": [1]},
        "ngram_vocab_size_base": {"ple_layer_ids": [1]},
        "heads_per_ngram": {"ple_layer_ids": [1], "ngram_vocab_size_base": 100},
        "make_ngram_vocab_size_divisible_by": {
            "ple_layer_ids": [1],
            "ngram_vocab_size_base": 100,
        },
        "engram_max_ngram_size": {
            "engram_layer_ids": [1],
            "engram_num_embeddings": [100],
        },
        "engram_n_heads": {"engram_layer_ids": [1], "engram_num_embeddings": [100]},
        "engram_head_dim": {"engram_layer_ids": [1], "engram_num_embeddings": [100]},
    }
    return make_hf_config(
        "moe", text_overrides={**context_by_field[field_name], field_name: field_value}
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        *[
            pytest.param(field_name, bad_value, id=f"{field_name}-{bad_id}")
            for field_name in (
                "ple_embed_dim",
                "ple_conv_kernel_size",
                "ngram_size",
                "ngram_vocab_size_base",
                "heads_per_ngram",
                "make_ngram_vocab_size_divisible_by",
                "engram_max_ngram_size",
                "engram_n_heads",
                "engram_head_dim",
            )
            for bad_id, bad_value in (("true", True), ("float", 1.5), ("neg1", -1))
        ],
        pytest.param("ple_embed_dim", 0, id="ple_embed_dim-zero"),
        pytest.param("ple_conv_kernel_size", 0, id="ple_conv_kernel_size-zero"),
        pytest.param("ngram_size", 0, id="ngram_size-zero"),
        pytest.param("heads_per_ngram", 0, id="heads_per_ngram-zero"),
        pytest.param(
            "make_ngram_vocab_size_divisible_by",
            0,
            id="make_ngram_vocab_size_divisible_by-zero",
        ),
        pytest.param("engram_max_ngram_size", 0, id="engram_max_ngram_size-zero"),
        pytest.param("engram_max_ngram_size", 1, id="engram_max_ngram_size-one"),
        pytest.param("engram_n_heads", 0, id="engram_n_heads-zero"),
        pytest.param("engram_head_dim", 0, id="engram_head_dim-zero"),
    ],
)
def test_new_hf_host_table_scalar_int_fields_reject_invalid_values(
    field_name: str, invalid_value: object
) -> None:
    """Verify host-table HF scalar int fields reject bools, floats, and out-of-range."""
    config_mapping = _build_host_scalar_int_hf_config(field_name, invalid_value)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=re.escape(field_name),
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-host-scalar-int")


def _assert_zero_host_scalar_profile(
    field_name: str, profile: models.ModelProfile
) -> None:
    """Assert expected zero-preservation invariants for one host-table scalar field."""
    if field_name == "ngram_vocab_size_base":
        assert profile.host_tables
        assert profile.host_tables[0].table_bytes_total == 0
    else:
        msg = f"Unexpected zero-allowed field: {field_name!r}"
        raise ValueError(msg)


@pytest.mark.parametrize("field_name", ["ngram_vocab_size_base"])
def test_hf_host_table_zero_allowed_ngram_vocab_preserves_zero(
    field_name: str,
) -> None:
    """Verify explicit zero is accepted for zero-allowed ngram_vocab_size_base."""
    profile = models.parse_hf_config_profile(
        _build_host_scalar_int_hf_config(field_name, 0),
        name=f"zero-{field_name}",
    )
    _assert_zero_host_scalar_profile(field_name, profile)


@pytest.mark.parametrize(
    ("expected_field", "apply_profile_override", "preset_overrides"),
    [
        pytest.param(
            "host_tables",
            lambda profile: replace(
                profile,
                host_tables=(
                    build_engram_host_table(
                        name="ple",
                        layers=(4,),
                        table_bytes_total=64,
                        h2d_bytes_per_token=16.0,
                        shard_axis="tp",
                    ),
                ),
            ),
            {
                "host_tables": [
                    {
                        "name": "ple",
                        "layers": [4],
                        "table_bytes_total": 64,
                        "h2d_bytes_per_token": 16.0,
                    }
                ]
            },
            id="host_tables-layer_oob",
        ),
        pytest.param(
            "host_tables",
            lambda profile: replace(
                profile,
                host_tables=(
                    build_engram_host_table(
                        name="ple",
                        layers=(1, 1),
                        table_bytes_total=64,
                        h2d_bytes_per_token=16.0,
                        shard_axis="tp",
                    ),
                ),
            ),
            {
                "host_tables": [
                    {
                        "name": "ple",
                        "layers": [1, 1],
                        "table_bytes_total": 64,
                        "h2d_bytes_per_token": 16.0,
                    }
                ]
            },
            id="host_tables-layer_duplicate",
        ),
    ],
)
def test_finalize_and_preset_reject_invalid_host_table_layer_refs(
    expected_field: str,
    apply_profile_override: Callable[[models.ModelProfile], models.ModelProfile],
    preset_overrides: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify finalize_model_profile and presets reject invalid host_tables layers."""
    base_profile = models.parse_hf_config_profile(
        make_hf_config("dense", num_layers=4), name="direct-layer-check"
    )
    bad_direct_profile = apply_profile_override(base_profile)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.finalize_model_profile(bad_direct_profile)

    write_single_preset_json(tmp_path, preset_overrides)
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("ngram_size", 0, id="ngram_zero"),
        pytest.param("ngram_size", -1, id="ngram_negative"),
        pytest.param("dtype", "bogus", id="dtype_bogus"),
        pytest.param("dtype", "int4", id="dtype_int4"),
    ],
)
def test_ple_state_bytes_rejects_invalid_ngram_and_dtype(
    field_name: str,
    bad_value: object,
) -> None:
    """Verify PLE state sizing rejects non-positive ngram_size and invalid dtype."""
    config = make_hf_config(
        "dense", text_overrides={"ple_layer_ids": [1], field_name: bad_value}
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config, name="bad-ple")


def test_ple_state_bytes_accepts_torch_prefix() -> None:
    """Verify PLE state sizing strips `torch.` prefix identically to bare dtype."""
    bare_dtype_config = make_hf_config(
        "dense", text_overrides={"ple_layer_ids": [1], "dtype": "bfloat16"}
    )
    bare_profile = models.parse_hf_config_profile(bare_dtype_config, name="ple-bf16")

    prefixed_dtype_config = make_hf_config(
        "dense", text_overrides={"ple_layer_ids": [1], "dtype": "torch.bfloat16"}
    )
    prefixed_profile = models.parse_hf_config_profile(
        prefixed_dtype_config, name="ple-torch-bf16"
    )
    assert prefixed_profile.host_tables
    assert bare_profile.host_tables
    assert (
        prefixed_profile.host_tables[0].state_bytes_per_request
        == bare_profile.host_tables[0].state_bytes_per_request
    )


def test_hf_engram_small_head_dim_rounds_up_scale_bytes() -> None:
    """Verify engram_head_dim < ENGRAM_SCALE_BLOCK_SIZE still reserves 1 scale byte."""
    num_embeddings = 1024
    small_engram_head_dim = 16
    config = make_hf_config(
        "dense",
        num_layers=4,
        text_overrides={
            "engram_layer_ids": [1],
            "engram_num_embeddings": [num_embeddings],
            "engram_head_dim": small_engram_head_dim,
        },
    )
    profile = models.parse_hf_config_profile(config, name="small-engram-hd")
    assert len(profile.host_tables) == 1
    expected_orders = 3
    expected_heads = 8
    expected_row_bytes = small_engram_head_dim + math.ceil(
        small_engram_head_dim / constants.ENGRAM_SCALE_BLOCK_SIZE
    )
    assert profile.host_tables[0].table_bytes_total == (
        num_embeddings * expected_row_bytes
    )
    assert profile.host_tables[0].h2d_bytes_per_token == pytest.approx(
        float(expected_orders * expected_heads * expected_row_bytes)
    )


def test_pp_fusion_breaks_stage_cuts_ced_host_tables_and_v6e_cores_per_host() -> None:
    """Verify PP stage-cut breaks, per-layer CED host tables, and v6e sharding."""
    engram_l1 = build_engram_host_table(
        name="engram_l1",
        layers=(1,),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=1024.0,
        hbm_resident=False,
    )
    pp8_profile = build_host_table_profile(
        "pp8-break-profile", num_layers=48, host_tables=(engram_l1,)
    )
    pp8_workload = make_workload("decode", batch=8, tp=1, dp=1, pp=8, context=1024)
    effective_groups, is_explicit_or_break = vmem.active_layer_groups(
        pp8_profile, pp8_workload
    )
    assert effective_groups == (1, 5, 6, 6, 6, 6, 6, 6, 6)
    assert is_explicit_or_break is True

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    cross_pp_workload = replace(pp8_workload, layer_groups=(1, 7, 4, 6, 6, 6, 6, 6, 6))
    cross_pp_report = advisor.advise(pp8_profile, cross_pp_workload, tpu7x)
    assert not scope_map(cross_pp_report.scopes)["layer_group"].feasible

    search_report = advisor.search_layer_groups(pp8_profile, pp8_workload, tpu7x)
    by_groups = {cand.layer_groups: cand for cand in search_report.candidates}
    assert (1, 5, 6, 6, 6, 6, 6, 6, 6) in by_groups
    assert by_groups[(1, 5, 6, 6, 6, 6, 6, 6, 6)].feasible

    ced_sparse = make_sparse_spec(
        kind="csa",
        window_tokens=128,
        window_bytes_per_token=1024.0,
        select_tokens=512,
    )
    enc_table = build_engram_host_table(
        name="tbl_enc",
        layers=(1,),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=1_048_576.0,
        hbm_resident=False,
        dense_proj_params=256_000_000,
    )
    dec_table = replace(enc_table, name="tbl_dec", layers=(25,))
    enc_profile = build_host_table_profile(
        "ced-host-enc",
        num_layers=40,
        ced_boundary=20,
        sparse_attn=ced_sparse,
        host_tables=(enc_table,),
    )
    dec_profile = build_host_table_profile(
        "ced-host-dec",
        num_layers=40,
        ced_boundary=20,
        sparse_attn=ced_sparse,
        host_tables=(dec_table,),
    )
    ced_prefill = make_workload(
        "prefill",
        batch=1,
        isl=2048,
        tp=8,
        dp=1,
        execution="ced",
        dispatch_regime="zero_floor",
    )
    enc_est = scope_map(advisor.evaluate_scopes(enc_profile, ced_prefill, tpu7x))[
        "per_op"
    ]
    dec_est = scope_map(advisor.evaluate_scopes(dec_profile, ced_prefill, tpu7x))[
        "per_op"
    ]
    assert dec_est.compute_us < enc_est.compute_us
    assert dec_est.step_bound_us < enc_est.step_bound_us

    v6e = advisor.resolve_chip_spec("v6e")
    expected_tpu7x_cores_per_host = 8
    expected_v6e_cores_per_host = 4
    assert tpu7x.cores_per_host == expected_tpu7x_cores_per_host
    assert v6e.cores_per_host == expected_v6e_cores_per_host
    shard_table = build_engram_host_table(
        name="dp_local_tbl",
        layers=(1,),
        table_bytes_total=80_000_000_000,
        h2d_bytes_per_token=0.0,
        hbm_resident=True,
        shard_axis="dp_local",
    )
    base_shard_profile = build_host_table_profile(
        "shard-base", num_layers=8, host_tables=()
    )
    with_shard_profile = replace(base_shard_profile, host_tables=(shard_table,))
    dp8_workload = make_workload("decode", batch=8, tp=1, dp=8, context=1024)
    tpu7x_delta_gb = (
        advisor.advise(with_shard_profile, dp8_workload, tpu7x).hbm_used_gb
        - advisor.advise(base_shard_profile, dp8_workload, tpu7x).hbm_used_gb
    )
    v6e_delta_gb = (
        advisor.advise(with_shard_profile, dp8_workload, v6e).hbm_used_gb
        - advisor.advise(base_shard_profile, dp8_workload, v6e).hbm_used_gb
    )
    assert tpu7x_delta_gb == pytest.approx(10.0, abs=0.01)
    assert v6e_delta_gb == pytest.approx(20.0, abs=0.01)


def test_ple_ngram_validation_and_zero_vocab_behavior() -> None:
    """Reject ngram_size<2 and indivisible ple_embed_dim while keeping zero vocab."""
    with pytest.raises(models.UnsupportedArchitectureError, match="ngram_size"):
        models.compute_ple_table_bytes(
            {"ngram_vocab_size_base": 0, "ngram_size": 1, "heads_per_ngram": 4},
            ple_layer_count=2,
            ple_dim=256,
        )
    with pytest.raises(models.UnsupportedArchitectureError, match="divisible"):
        models.compute_ple_table_bytes(
            {"ngram_vocab_size_base": 0, "ngram_size": 3, "heads_per_ngram": 4},
            ple_layer_count=2,
            ple_dim=250,
        )
    with pytest.raises(models.UnsupportedArchitectureError, match="divisible"):
        models.compute_ple_table_bytes(
            {"ngram_vocab_size_base": 4096, "ngram_size": 3, "heads_per_ngram": 4},
            ple_layer_count=2,
            ple_dim=250,
        )

    zero_cfg = make_hf_config(
        "dense",
        num_layers=4,
        hidden_size=512,
        text_overrides={
            "ple_layer_ids": [1, 2],
            "ple_embed_dim": 256,
            "ngram_vocab_size_base": 0,
            "ngram_size": 3,
            "heads_per_ngram": 4,
        },
    )
    zero_profile = models.parse_hf_config_profile(zero_cfg, name="ple-zero-vocab")
    assert len(zero_profile.host_tables) == 1
    assert zero_profile.host_tables[0].table_bytes_total == 0
    assert zero_profile.host_tables[0].h2d_bytes_per_token > 0.0

    bad_ngram_cfg = make_hf_config(
        "dense",
        num_layers=4,
        hidden_size=512,
        text_overrides={
            "ple_layer_ids": [1],
            "ple_embed_dim": 256,
            "ngram_vocab_size_base": 4096,
            "ngram_size": 1,
            "heads_per_ngram": 4,
        },
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="ngram_size"):
        models.parse_hf_config_profile(bad_ngram_cfg, name="ple-bad-ngram")

    indivisible_cfg = make_hf_config(
        "dense",
        num_layers=4,
        hidden_size=512,
        text_overrides={
            "ple_layer_ids": [1],
            "ple_embed_dim": 250,
            "ngram_vocab_size_base": 4096,
            "ngram_size": 3,
            "heads_per_ngram": 4,
        },
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="divisible"):
        models.parse_hf_config_profile(indivisible_cfg, name="ple-indivisible")


def test_host_table_validation_layer_families_and_empty_offload_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate overrides, table specs, preset keys, family tags, and empty layers."""
    with pytest.raises(errors.MegakernelConfigError, match="Duplicate"):
        specs.parse_host_table_hbm_overrides((("ple", True), ("ple", False)))

    with pytest.raises(errors.MegakernelConfigError, match="Duplicate"):
        make_workload(
            "decode",
            host_table_hbm_overrides=(("engram_l1", True), ("engram_l1", False)),
        )

    with pytest.raises(errors.MegakernelConfigError):
        specs.HostTableBreakSpec(
            name=" ple ",
            layers=(1,),
            table_bytes_total=1024,
            h2d_bytes_per_token=64.0,
        )

    dup_a = build_engram_host_table(name="dup_tbl", layers=(1,), hbm_resident=True)
    dup_b = build_engram_host_table(name="dup_tbl", layers=(2,), hbm_resident=True)
    with pytest.raises(errors.MegakernelConfigError, match="duplicate"):
        make_profile("dup-tables", num_layers=8, host_tables=(dup_a, dup_b))

    write_single_preset_json(
        tmp_path,
        {
            "host_tables": [
                {
                    "name": "ple",
                    "layers": [1],
                    "table_bytes_total": 1024,
                    "unexpected_key": 123,
                }
            ]
        },
    )
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match="Unknown"):
        models.load_model_presets()

    no_layers_tbl = build_engram_host_table(
        name="empty_tbl", layers=(), table_bytes_total=1024, hbm_resident=False
    )
    layer0_tbl = build_engram_host_table(
        name="l0_tbl", layers=(0,), table_bytes_total=1024, hbm_resident=False
    )
    layer1_tbl = build_engram_host_table(
        name="l1_tbl", layers=(1,), table_bytes_total=1024, hbm_resident=False
    )
    empty_profile = make_profile(
        "fam-empty", num_layers=8, ced_boundary=0, host_tables=(no_layers_tbl,)
    )
    layer0_profile = make_profile(
        "fam-l0", num_layers=8, ced_boundary=0, host_tables=(layer0_tbl,)
    )
    layer1_profile = make_profile(
        "fam-l1", num_layers=8, ced_boundary=0, host_tables=(layer1_tbl,)
    )
    assert "fusion_break" not in empty_profile.layer_families
    assert "fusion_break" not in layer0_profile.layer_families
    assert "fusion_break" in layer1_profile.layer_families

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    for pp_ranks in (1, 4):
        workload = make_workload("decode", batch=8, tp=1, dp=1, pp=pp_ranks)
        with pytest.raises(errors.MegakernelConfigError, match="non-empty layers"):
            advisor.advise(empty_profile, workload, tpu7x)


def test_pcie_binding_unit_derating_bracket_and_unresolved_assumption() -> None:
    """Verify PCIe binding unit, eta_hbm derating, upper bracket, and assumptions."""
    heavy_pcie = build_engram_host_table(
        name="huge_pcie",
        layers=(1,),
        table_bytes_total=1_000_000_000,
        h2d_bytes_per_token=100_000_000.0,
        hbm_resident=False,
    )
    profile = make_profile(
        "pcie-dominated",
        num_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=1,
        head_dim=64,
        intermediate_size=512,
        host_tables=(heavy_pcie,),
    )
    workload = make_workload(
        "decode", batch=4, tp=1, dp=1, pp=1, dispatch_regime="zero_floor"
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    report = advisor.advise(profile, workload, tpu7x)
    per_op = scope_map(report)["per_op"]
    assert per_op.binding_unit == "pcie"
    assert report.binding_unit == "pcie"
    assert per_op.step_achievable_us == pytest.approx(
        per_op.step_bound_us / specs.EfficiencySpec().eta_hbm, rel=0.02
    )
    assert per_op.step_upper_us == pytest.approx(per_op.step_bound_us * 2.0, rel=0.02)

    pcie_assumptions = [
        item
        for item in report.unresolved_assumptions
        if item["name"] == "pcie_h2d_bw_bytes_per_s"
    ]
    assert len(pcie_assumptions) == 1
    assert pcie_assumptions[0]["unit"] == "GB/s"
    assert pcie_assumptions[0]["band"] == [32.0, 64.0]
    pcie_sensitivity = specs.as_scalar_number(pcie_assumptions[0]["sensitivity_us"])
    assert pcie_sensitivity is not None
    assert pcie_sensitivity > 0.0


def test_pp_per_stage_h2d_floor_peak_groups_and_tp_sharded_ple_collectives() -> None:
    """Verify per-stage H2D PP summation, peak groups, and TP HBM PLE all-reduce."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    stage0_offload = build_engram_host_table(
        name="stage0_tbl",
        layers=(1,),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=64_000_000.0,
        hbm_resident=False,
    )
    zero_stage0_offload = replace(stage0_offload, h2d_bytes_per_token=0.0)
    stage0_profile = build_host_table_profile(
        "pp4-stage0", num_layers=16, host_tables=(stage0_offload,)
    )
    zero_stage0_profile = build_host_table_profile(
        "pp4-zero-stage0", num_layers=16, host_tables=(zero_stage0_offload,)
    )
    pp4_workload = make_workload(
        "decode", batch=4, tp=1, dp=1, pp=4, dispatch_regime="zero_floor"
    )
    stage0_report = advisor.advise(stage0_profile, pp4_workload, tpu7x)
    zero_stage0_report = advisor.advise(zero_stage0_profile, pp4_workload, tpu7x)
    stage0_e2e_us = float(stage0_report.metrics["step_floor_us"]["value"])
    zero_stage0_e2e_us = float(zero_stage0_report.metrics["step_floor_us"]["value"])
    # Stage-0 table offload charges H2D once (4000 us at 64 GB/s) rather than 4x.
    assert stage0_e2e_us - zero_stage0_e2e_us == pytest.approx(4_000.0, rel=0.05)

    asym_breaks = build_engram_host_table(
        name="asym_tbl",
        layers=(1, 2),
        table_bytes_total=100_000_000,
        h2d_bytes_per_token=1024.0,
        hbm_resident=False,
    )
    asym_profile = build_host_table_profile(
        "pp4-asym", num_layers=16, host_tables=(asym_breaks,)
    )
    asym_plan = roofline.build_stage_plan(asym_profile, pp4_workload, tpu7x)
    assert asym_plan.slowest_stage.start_layer == 0
    expected_peak_groups = 3
    asym_lg = scope_map(advisor.evaluate_scopes(asym_profile, pp4_workload, tpu7x))[
        "layer_group"
    ]
    assert asym_lg.ops_per_step == expected_peak_groups

    tp_ple = specs.HostTableBreakSpec(
        name="ple",
        layers=(1, 2),
        table_bytes_total=800_000_000,
        h2d_bytes_per_token=8_000_000.0,
        hbm_resident=True,
        shard_axis="tp",
    )
    unsharded_ple = replace(tp_ple, shard_axis="dp_local")
    zero_h2d_ple = replace(tp_ple, h2d_bytes_per_token=0.0)
    tp_profile = make_profile(
        "ple-tp",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        host_tables=(tp_ple,),
    )
    unsharded_profile = replace(tp_profile, host_tables=(unsharded_ple,))
    zero_h2d_profile = replace(tp_profile, host_tables=(zero_h2d_ple,))
    tp4_workload = make_workload(
        "decode", batch=8, tp=4, dp=1, pp=1, dispatch_regime="zero_floor"
    )
    tp_est = scope_map(advisor.evaluate_scopes(tp_profile, tp4_workload, tpu7x))[
        "per_op"
    ]
    unsharded_est = scope_map(
        advisor.evaluate_scopes(unsharded_profile, tp4_workload, tpu7x)
    )["per_op"]
    zero_h2d_est = scope_map(
        advisor.evaluate_scopes(zero_h2d_profile, tp4_workload, tpu7x)
    )["per_op"]
    assert tp_est.hbm_us < unsharded_est.hbm_us
    assert tp_est.comm_us > zero_h2d_est.comm_us


def test_host_table_summary_listing_recommend_parallelism_and_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify summary, model listing, recommend_parallelism, and CLI flags."""
    ple_table = build_engram_host_table(
        name="ple", layers=(1,), table_bytes_total=100_000_000, hbm_resident=True
    )
    profile = make_profile(
        "cli-host-model",
        num_layers=8,
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=1024,
        ced_boundary=4,
        host_tables=(ple_table,),
    )
    base_workload = make_workload(
        "decode",
        batch=8,
        host_table_hbm_overrides=(("ple", False),),
        execution="full",
    )
    rec = regimes.recommend_parallelism(
        profile,
        "tpu7x",
        options=regimes.ParallelismSearchOptions(base_workload=base_workload, dp=1),
    )
    assert rec.host_table_hbm_overrides == (("ple", False),)
    assert rec.execution == "full"

    report = advisor.advise(profile, base_workload, "tpu7x")
    summary = text_format.format_advisor_summary(report, explain=True, unresolved=True)
    assert "Execution: full | Host-Table Overrides: ple=cpu" in summary
    assert "Host Tables: ple: residency=cpu" in summary
    assert "pcie_bw=[32.0..64.0] GB/s" in summary
    assert "pcie_h2d_bw_bytes_per_s" in summary

    preset_slug = "synthetic-host-listing"
    preset_layout = advisor.ParallelLayout(
        tp=8,
        ep=1,
        dp=1,
        pp=1,
        execution="ced",
        spec_tokens=2,
        host_table_hbm_overrides=(("ple", False),),
    )
    monkeypatch.setitem(models.MODEL_PRESETS, preset_slug, profile)
    monkeypatch.setitem(models.REGISTERED_MODEL_ALIASES, preset_slug, preset_slug)
    monkeypatch.setitem(cli.MODEL_PRESET_DTYPE_BASIS, preset_slug, "config")
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS,
        preset_slug,
        regimes.DeploymentPreset(decode=preset_layout, prefill=preset_layout),
    )
    listing = cli.format_model_listing()
    assert preset_slug in listing
    assert "ced_boundary=4" in listing
    assert "host_tables:" in listing
    assert "execution=ced" in listing
    assert "spec_tokens=2" in listing
    assert "host_table_hbm=ple=cpu" in listing

    assert "--host-table-hbm" in cli.FLAG_APPLICABILITY_TABLE["calibrate"]
    with pytest.raises(SystemExit):
        cli.main(
            [
                "calibrate",
                "--trace",
                "trace.json",
                "--out",
                "out.json",
                "--host-table-hbm",
                "ple=true",
            ]
        )

    with pytest.raises(errors.MegakernelConfigError, match="Duplicate"):
        cli.main(
            [
                "--model",
                preset_slug,
                "--host-table-hbm",
                "ple=true",
                "--host-table-hbm",
                "ple=false",
            ]
        )

    capsys.readouterr()
    assert (
        cli.main(
            [
                "--model",
                preset_slug,
                "--regime-sweep",
                "--host-table-hbm",
                "ple=true",
                "--json",
            ]
        )
        == 0
    )
    sweep_json = json.loads(capsys.readouterr().out)
    assert sweep_json["regimes"]

    assert (
        cli.main(
            [
                "--model",
                preset_slug,
                "--search-layer-groups",
                "--host-table-hbm",
                "ple=false",
                "--json",
            ]
        )
        == 0
    )
    search_json = json.loads(capsys.readouterr().out)
    assert search_json["candidates"]


def test_pp_hybrid_csa_and_host_table_selects_slower_stage_over_csa_owner_count() -> (
    None
):
    """Select the truly slower Stage 0 even when Stage 1 owns more CSA indexers."""
    chip_spec = make_chip("hbm")
    num_layers = 8
    pp_degree = 2
    stage1_index_owners = tuple(
        specs.SparseCacheOwner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=128,
            elem_bytes=1.0,
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(layer_idx,),
        )
        for layer_idx in range(4, num_layers)
    )
    hybrid_profile = make_profile(
        "hybrid-csa-host-table-pp2",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=2048,
        weight_dtype="fp8",
        kv_dtype="fp8",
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
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(0, 1, 2, 3),
                ),
                specs.SparseCacheOwner(
                    layer=4,
                    record_tokens=4.0,
                    record_elems=256,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(4, 5, 6, 7),
                ),
            ),
            index_owners=(
                specs.SparseCacheOwner(
                    layer=0,
                    record_tokens=4.0,
                    record_elems=128,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(0, 1, 2, 3),
                ),
                *stage1_index_owners,
            ),
        ),
        host_tables=(
            build_engram_host_table(
                name="stage0_engram",
                layers=(1, 2),
                table_bytes_total=500_000_000,
                h2d_bytes_per_token=64_000_000.0,
                hbm_resident=False,
                dense_proj_params=200_000_000,
            ),
        ),
    )
    pp2_workload = make_workload(
        "decode",
        batch=8,
        isl=2048,
        osl=128,
        tp=1,
        dp=1,
        pp=pp_degree,
        dispatch_regime="zero_floor",
    )
    stage_plan = roofline.build_stage_plan(hybrid_profile, pp2_workload, chip_spec)
    assert stage_plan.slowest_stage.stage_index == 0

    no_table_profile = replace(
        hybrid_profile, name="hybrid-csa-only-pp2", host_tables=()
    )
    no_table_plan = roofline.build_stage_plan(no_table_profile, pp2_workload, chip_spec)
    assert no_table_plan.slowest_stage.stage_index == 1
    stage1_per_op = scope_map(
        advisor.evaluate_scopes(no_table_profile, pp2_workload, chip_spec)
    )["per_op"]

    scopes = advisor.evaluate_scopes(hybrid_profile, pp2_workload, chip_spec)
    slowest_per_op = scope_map(scopes)["per_op"]
    totals = roofline.evaluate_pipeline_stage_totals(
        hybrid_profile, pp2_workload, chip_spec, scopes
    )["per_op"]
    handoff_us = (
        pp2_workload.batch
        * hybrid_profile.hidden_size
        * float(constants.BF16_BYTES)
        / chip_spec.ici_link_bw_bytes_per_s
        + chip_spec.collective_latency_s
    ) * 1e6
    assert slowest_per_op.step_bound_us - handoff_us > stage1_per_op.step_bound_us
    # `evaluate_scopes` includes one PP handoff by default; final stage 1 omits it.
    assert (totals.e2e_bound_us - slowest_per_op.step_bound_us) == pytest.approx(
        stage1_per_op.step_bound_us - handoff_us - stage1_per_op.host_head_us,
        abs=2.0 * ROUND_HALF_UNIT_US,
    )
    assert (
        totals.e2e_bound_us
        <= pp_degree * slowest_per_op.step_bound_us + handoff_us + ROUND_HALF_UNIT_US
    )
