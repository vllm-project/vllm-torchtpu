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
"""Verification tests for Flash megakernel advisor presets and unique features."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    ADVISOR_DATA_DIR,
    BYTES_PER_GB,
    build_preset_workload,
    compute_decoder_param_count,
    load_hf_snapshot,
    load_hf_snapshot_config,
    scope_by_name,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    constants,
    models,
    regimes,
    report,
    specs,
    text_format,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Mapping

TP_12, TP_EP_8, DP_8, EP_8 = 12, 8, 8, 8
DCP_4, DCP_8, DCP_16, PCP_2, PP_8 = 4, 8, 16, 2, 8
BATCH_8, BATCH_16, CONTEXT_4K, CONTEXT_8K, CONTEXT_32K = 8, 16, 4096, 8192, 32768
PREFILL_1K, PREFILL_2K, PREFILL_8K, CHUNK_256 = 1024, 2048, 8192, 256
SPEC_3, SPEC_5, SPEC_7 = 3, 5, 7
BLOCK_K_128, HALF_DIV, EXP_CED_12 = 128, 2, 12
HC_STREAMS_4, HC_LR_320, MHC_SINK_20 = 4, 320, 20
PLE_H2D, PLE_STATE = 2560.0, 184328
ENG_CAP_16K, ENG_H2D, ENG_OWNERS_4, MSA_CAP_2048 = 16384, 6336.0, 4, 2048
FORCED_10, FORCED_12, FORCED_16, FORCED_4 = 10, 12, 16, 4
FP32_BYTES, LR_SCRATCH_2, OP_3, EXACT_TOL = 4, 2, 3, 1e-9
HBM_TOL = 2.0 * (0.5 * 10.0 ** (-verdict.ROUND_GB_DECIMALS))


@dataclass(frozen=True)
class FlashExpectation:
    """Expected snapshot, deployment, CLI parity, and core-readiness values."""

    repo_id: str
    aliases: tuple[str, ...]
    kv_dtype: str
    state_dtype: str
    decode_axes: tuple[int, int, int, int]
    prefill_axes: tuple[int, int, int]
    saturation_axes: tuple[int, int, int, int]
    saturation_dp: int
    saturation_batch: int
    prefill_pp: int
    prefill_host_overrides: tuple[tuple[str, bool], ...]
    prefill_window: int
    decode_rec_scope: str
    verify_core_blockers: tuple[str, ...]
    verify_workload: advisor.WorkloadSpec
    cli_cmd: str
    cli_workload: advisor.WorkloadSpec
    cli_kv_dtype: str | None = None
    saturation_hbm_fits: bool = True


_W = advisor.WorkloadSpec
_MINIMAX_V_WL = _W(
    phase="verify", batch=8, spec_tokens=7, context=8192, tp=8, ep=8, dcp=4
)
_MINIMAX_V_WL = replace(_MINIMAX_V_WL, batch_explicit=True)
_QW_V = _W(phase="verify", batch=8, spec_tokens=3, context=4096, tp=8, ep=8, dcp=4)
_QW_C = _W(
    phase="decode",
    batch=16,
    context=4096,
    tp=8,
    ep=8,
    dcp=4,
    host_table_hbm_overrides=(("ple", False),),
)
_DS_V = _W(phase="verify", batch=8, spec_tokens=5, context=4096, tp=1, dp=8, ep=8)
_DS_H = (("engram_l1", True),)
_DS_C = _W(
    phase="prefill",
    batch=8,
    isl=1024,
    tp=1,
    dp=8,
    ep=8,
    execution="ced",
)
_DS_C = replace(
    _DS_C,
    osl=constants.DEFAULT_PREFILL_OSL,
    host_table_hbm_overrides=_DS_H,
    batch_explicit=True,
)
FLASH_EXPECTATIONS: dict[str, FlashExpectation] = {
    "qwen3.8-flash-next": FlashExpectation(
        repo_id="Qwen/Qwen3.8-Flash-Next-FP8",
        aliases=("qwen3.8-flash", "qwen3.8-flash-next-fp8"),
        kv_dtype="fp8",
        state_dtype="fp32",
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, SPEC_3),
        prefill_axes=(1, 1, 1),
        saturation_axes=(2, 4, TP_EP_8, 1),
        saturation_dp=4,
        saturation_batch=constants.SATURATION_BATCH_CAP,
        prefill_pp=PP_8,
        prefill_host_overrides=(("ple", False),),
        prefill_window=PREFILL_8K,
        decode_rec_scope="whole_step",
        verify_core_blockers=("family_not_in_core", "kv_or_state_dtype_not_in_core"),
        verify_workload=_QW_V,
        cli_cmd=(
            "--model qwen3.8-flash-next --phase decode --batch 16 --context 4096"
            " --tp 8 --ep 8 --dcp 4 --host-table-hbm ple=cpu --json"
        ),
        cli_workload=replace(_QW_C, batch_explicit=True),
    ),
    "deepseek-v4.1-flash": FlashExpectation(
        repo_id="deepseek-ai/DeepSeek-V4.1-Flash",
        aliases=("deepseek-v4.1-flash", "deepseek-v41-flash"),
        kv_dtype="fp8",
        state_dtype="bf16",
        decode_axes=(1, EP_8, 1, SPEC_5),
        prefill_axes=(1, EP_8, 1),
        saturation_axes=(1, DP_8, EP_8, 1),
        saturation_dp=DP_8,
        saturation_batch=constants.SATURATION_BATCH_CAP,
        prefill_pp=1,
        prefill_host_overrides=(),
        prefill_window=PREFILL_1K,
        decode_rec_scope="layer_group",
        verify_core_blockers=(
            "all_to_all_not_in_core",
            "family_not_in_core",
            "dtype_not_in_core",
        ),
        verify_workload=_DS_V,
        cli_cmd=(
            "--model deepseek-v4.1-flash --phase prefill --batch 8 --isl 1024"
            " --tp 1 --dp 8 --ep 8 --execution ced"
            " --host-table-hbm engram_l1=hbm --json"
        ),
        cli_workload=_DS_C,
    ),
    "minimax-m3.1-flash": FlashExpectation(
        repo_id="MiniMaxAI/MiniMax-M3.1-Flash",
        aliases=("minimax-m3.1-flash",),
        kv_dtype="fp8",
        state_dtype="bf16",
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, SPEC_7),
        prefill_axes=(TP_EP_8, TP_EP_8, 1),
        saturation_axes=(TP_EP_8, 1, TP_EP_8, DCP_8),
        saturation_dp=1,
        saturation_batch=constants.SATURATION_BASE_BATCH,
        prefill_pp=1,
        prefill_host_overrides=(),
        prefill_window=PREFILL_2K,
        decode_rec_scope="whole_step",
        verify_core_blockers=("family_not_in_core", "dtype_not_in_core"),
        verify_workload=_MINIMAX_V_WL,
        cli_cmd=(
            "--model minimax-m3.1-flash --phase verify --batch 8 --spec-tokens 7"
            " --context 8192 --tp 8 --ep 8 --dcp 4"
            " --kv-dtype int4_per_token_head --json"
        ),
        cli_workload=_MINIMAX_V_WL,
        cli_kv_dtype="int4_per_token_head",
        saturation_hbm_fits=False,
    ),
}
FLASH_SLUGS: tuple[str, ...] = tuple(FLASH_EXPECTATIONS)


def _req_int(mapping: Mapping[str, object], key: str) -> int:
    """Read a strict non-bool integer scalar from a JSON mapping."""
    raw = mapping[key]
    assert type(raw) is int
    return raw


def _assert_flash_sparse_hc_and_tables(
    slug: str, preset: models.ModelProfile, text_cfg: Mapping[str, object]
) -> None:
    """Assert preset sparse attention, HC, and host-table specs against HF config."""
    sp, hc = preset.sparse_attn, preset.hyper_connection
    assert sp is not None
    if slug == "qwen3.8-flash-next":
        b = _req_int(text_cfg, "indexer_budget")
        r = _req_int(text_cfg, "indexer_compress_ratio")
        assert (sp.kind, sp.index_compress_ratio) == ("qsa", r)
        assert sp.select_tokens == (b // r + 1) * r - 1
        assert sp.index_heads == _req_int(text_cfg, "indexer_n_heads")
        assert sp.index_kv_heads == _req_int(text_cfg, "indexer_kv_heads")
        assert sp.index_dim == _req_int(text_cfg, "indexer_head_dim")
        assert preset.dcp_span == "kv_heads"
        assert hc is not None
        assert (hc.kind, hc.num_streams) == ("lowrank", HC_STREAMS_4)
        assert (hc.lowrank_dim, hc.has_final_mixer) == (HC_LR_320, True)
        assert len(preset.host_tables) == 1
        ple = preset.host_tables[0]
        assert (ple.name, ple.layers, ple.shard_axis) == ("ple", (1,), "tp")
        assert ple.hbm_resident is True
        assert ple.replicated_projection is True
        ple_dim = _req_int(text_cfg, "ple_embed_dim")
        assert ple.table_bytes_total == models.compute_ple_table_bytes(
            text_cfg, 1, ple_dim
        )
        assert ple.h2d_bytes_per_token == PLE_H2D
        assert ple.state_bytes_per_request == PLE_STATE
        return
    if slug == "deepseek-v4.1-flash":
        assert sp.kind == "csa"
        assert sp.select_tokens == _req_int(text_cfg, "index_topk")
        assert sp.window_tokens == _req_int(text_cfg, "sliding_window")
        assert len(sp.kv_owners) == len(
            specs.int_tuple(text_cfg["kv_source_layer_ids"], "kv")
        )
        assert len(sp.index_owners) == len(
            specs.int_tuple(text_cfg["index_source_layer_ids"], "idx")
        )
        assert preset.dcp_span == "kv_heads"
        assert hc is not None
        assert (hc.kind, hc.num_streams, hc.sinkhorn_iters) == (
            "mhc",
            HC_STREAMS_4,
            MHC_SINK_20,
        )
        assert tuple(t.name for t in preset.host_tables) == ("engram_l1", "engram_l14")
        assert all(
            not t.hbm_resident and t.shard_axis == "dp_local"
            for t in preset.host_tables
        )
        assert all(t.h2d_bytes_per_token == ENG_H2D for t in preset.host_tables)
        return
    sp_cfg = specs.as_mapping(text_cfg["sparse_attention_config"])
    assert sp_cfg is not None
    assert (sp.kind, sp.window_tokens, sp.select_tokens) == ("msa", 0, MSA_CAP_2048)
    assert preset.dcp_span == "tp_group"
    assert sp.index_heads == _req_int(sp_cfg, "sparse_num_index_heads")
    assert sp.index_dim == _req_int(sp_cfg, "sparse_index_dim")


@pytest.mark.parametrize("preset_slug", FLASH_SLUGS)
def test_flash_snapshot_parity_aliases_and_hub_manifest(preset_slug: str) -> None:
    """Verify Flash snapshot parity, aliases, dtypes, and hub_param_totals.json."""
    exp = FLASH_EXPECTATIONS[preset_slug]
    snap = load_hf_snapshot(preset_slug)
    raw_cfg = specs.as_mapping(snap["config"])
    assert raw_cfg is not None
    text_cfg = specs.as_mapping(raw_cfg["text_config"])
    assert text_cfg is not None

    resolved = models.model_profile_from_hf_config(raw_cfg)
    preset = models.resolve_model_profile(preset_slug)
    assert resolved.name == preset_slug
    for alias in (*exp.aliases, exp.repo_id, str(snap["repo_id"])):
        assert models.resolve_model_profile(alias).name == preset_slug

    diffs = [
        f.name
        for f in dataclasses.fields(models.ModelProfile)
        if f.name not in {"name", "dtype_source"}
        and getattr(resolved, f.name) != getattr(preset, f.name)
    ]
    assert diffs == []
    assert preset.num_layers == _req_int(text_cfg, "num_hidden_layers")
    assert preset.hidden_size == _req_int(text_cfg, "hidden_size")
    assert (preset.kv_dtype, preset.state_dtype) == (exp.kv_dtype, exp.state_dtype)
    assert models.default_serving_state_dtype(preset.model_type) == exp.state_dtype

    hub_doc = json.loads(
        (ADVISOR_DATA_DIR / "hub_param_totals.json").read_text("utf-8")
    )
    rec = hub_doc["models"][preset_slug]
    assert (rec["repo_id"], rec["hub_sha"], rec["snapshot_revision"]) == (
        exp.repo_id,
        str(snap["revision"]),
        str(snap["revision"]),
    )
    assert type(rec["safetensors_total"]) is int
    assert rec["safetensors_total"] > 0
    assert rec["out_of_scope_components"]
    _assert_flash_sparse_hc_and_tables(preset_slug, preset, text_cfg)


@pytest.mark.parametrize("preset_slug", FLASH_SLUGS)
def test_flash_deployments_cli_sweep_and_core_readiness_smoke(
    preset_slug: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify deployment topologies, CLI JSON/sweep parity, and core readiness."""
    exp = FLASH_EXPECTATIONS[preset_slug]
    dep = models.DEPLOYMENT_PRESETS[preset_slug]
    assert (dep.decode.tp, dep.decode.ep, dep.decode.dcp, dep.decode.spec_tokens) == (
        exp.decode_axes
    )
    assert (dep.prefill.tp, dep.prefill.ep, dep.prefill.dcp) == exp.prefill_axes
    sat_p = dep.saturation
    assert sat_p is not None
    assert (sat_p.tp, sat_p.dp, sat_p.ep, sat_p.dcp) == exp.saturation_axes
    assert dep.prefill_windows == (exp.prefill_window,)

    sw = advisor.advise_regimes(preset_slug, "tpu7x")
    pre_p, sat_par = sw.prefill_parallelism, sw.saturation_parallelism
    assert pre_p is not None
    assert (pre_p.pp, pre_p.host_table_hbm_overrides) == (
        exp.prefill_pp,
        exp.prefill_host_overrides,
    )
    assert sat_par is not None
    assert sat_par.dp == exp.saturation_dp

    labels = [e.label for e in sw.regimes]
    assert len(labels) == len(set(labels))
    pw = next(
        e
        for e in sw.regimes
        if e.label == f"Preset Prefill Window (W={exp.prefill_window})"
    )
    assert pw.hbm_fits is True
    got_ovr = (
        specs.workload_spec_from_serialized(pw.workload)
        .with_layout(dep.prefill)
        .effective_host_table_hbm_overrides
    )
    assert got_ovr == exp.prefill_host_overrides
    dec_med = next(e for e in sw.regimes if e.label.startswith("Decode Med"))
    assert (dec_med.hbm_fits, dec_med.recommended_scope) == (True, exp.decode_rec_scope)
    sat = next(e for e in sw.regimes if e.label.startswith("Decode Saturated"))
    assert (sat.workload["batch"], sat.hbm_fits) == (
        exp.saturation_batch,
        exp.saturation_hbm_fits,
    )

    vr = advisor.advise(preset_slug, exp.verify_workload, "tpu7x")
    assert (vr.hbm_fits, vr.core_support, vr.core_ready, vr.core_ready_scope) == (
        True,
        "outside_core_limits",
        False,
        "per_op",
    )
    assert set(exp.verify_core_blockers) <= set(vr.core_blockers)

    assert advisor.main(exp.cli_cmd.split()) == 0
    cli_single = json.loads(capsys.readouterr().out)
    target = (
        models.resolve_model_profile(preset_slug, kv_dtype=exp.cli_kv_dtype)
        if exp.cli_kv_dtype
        else preset_slug
    )
    assert cli_single == json.loads(
        json.dumps(advisor.advise(target, exp.cli_workload, "tpu7x").to_dict())
    )
    assert advisor.main(["--model", preset_slug, "--regime-sweep", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(sw.to_dict()))


def test_qwen38_pp8_ple_offload_and_fp32_gdn_invariants() -> None:
    """Verify Qwen3.8 PP8 PLE offload, FP32 GDN state, HC delta, and identity."""
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    ple = preset.host_tables[0]
    tpu7x, v6e = advisor.resolve_chip_spec("tpu7x"), advisor.resolve_chip_spec("v6e")

    adv, sc = advisor.advise, scope_by_name
    pre_base = build_preset_workload("qwen3.8-flash-next", "prefill", isl=PREFILL_8K)
    assert pre_base.pp == PP_8
    pre_res_wl = replace(pre_base, host_table_hbm_overrides=(("ple", True),))
    pre_res, pre_off = adv(preset, pre_res_wl, tpu7x), adv(preset, pre_base, tpu7x)
    assert (pre_res.hbm_used_gb - pre_off.hbm_used_gb) == pytest.approx(
        ple.table_bytes_total / BYTES_PER_GB, abs=HBM_TOL
    )
    assert pre_off.hbm_fits is True
    assert "fusion_break" in sc(pre_off, "whole_step").blockers
    assert "fusion_break" not in sc(pre_res, "whole_step").blockers
    assert vmem.active_layer_groups(preset, pre_base) == (
        (1, 5, 6, 6, 6, 6, 6, 6, 6),
        True,
    )
    assert sc(pre_off, "layer_group").ops_per_step == HALF_DIV
    assert adv(preset, pre_res_wl, v6e).hbm_fits is False
    assert adv(preset, pre_base, v6e).hbm_fits is True

    dec_res_wl = build_preset_workload(
        "qwen3.8-flash-next", "decode", context=CONTEXT_4K
    )
    dec_off_wl = replace(dec_res_wl, host_table_hbm_overrides=(("ple", False),))
    dec_res, dec_off = adv(preset, dec_res_wl, tpu7x), adv(preset, dec_off_wl, tpu7x)
    assert sc(dec_res, "whole_step").feasible is True
    assert "fusion_break" in sc(dec_off, "whole_step").blockers
    assert vmem.active_layer_groups(preset, dec_off_wl) == (
        (1, preset.num_layers - 1),
        True,
    )
    assert sc(dec_off, "layer_group").ops_per_step == HALF_DIV
    assert (dec_res.hbm_used_gb - dec_off.hbm_used_gb) == pytest.approx(
        ple.table_bytes_total / (TP_EP_8 * BYTES_PER_GB), abs=HBM_TOL
    )

    ple_bw = _W(host_table_hbm_overrides=(("ple", True),))
    ple_opt = advisor.RegimeSweepOptions(base_workload=ple_bw)
    sw_ple = advisor.advise_regimes("qwen3.8-flash-next", tpu7x, options=ple_opt)
    assert sw_ple.prefill_parallelism is not None
    assert sw_ple.prefill_parallelism.host_table_hbm_overrides == (("ple", True),)

    assert (
        preset.weight_block_k,
        preset.expert_weight_block_k,
        preset.state_dtype,
    ) == (0, BLOCK_K_128, "fp32")
    id_prof = models.resolve_model_profile("qwen3.8-flash-next", act_dtype="bf16")
    assert id_prof == preset
    assert json.dumps(adv(id_prof, pre_base, tpu7x).to_dict()) == json.dumps(
        pre_off.to_dict()
    )

    no_hc = models.finalize_model_profile(
        replace(preset, layer_families=(), hyper_connection=None, residual_streams=1)
    )
    hc = preset.hyper_connection
    assert hc is not None
    streams, lowrank, hidden, layers = (
        hc.num_streams,
        hc.lowrank_dim,
        preset.hidden_size,
        preset.num_layers,
    )
    # Two sublayers (attention + MLP) per layer plus one final output mixer:
    # each boundary learns 2*streams*hidden*lowrank + streams^2*hidden weights.
    sublayers_per_layer = 2
    exp_hc_params = (
        layers
        * sublayers_per_layer
        * (2 * streams * hidden * lowrank + streams * streams * hidden)
        + 2 * streams * hidden * lowrank
    )
    assert compute_decoder_param_count(preset) - compute_decoder_param_count(no_hc) == (
        exp_hc_params
    )
    exp_vmem_d = (
        FP32_BYTES * (hc.num_streams - 1) * preset.hidden_size
        + LR_SCRATCH_2 * hc.lowrank_dim * constants.BF16_BYTES
    )
    got_vmem_d = (
        vmem.compute_per_token_vmem_bytes(preset, dec_res_wl)["residual_buffer_bytes"]
        - vmem.compute_per_token_vmem_bytes(no_hc, dec_res_wl)["residual_buffer_bytes"]
    )
    assert got_vmem_d == exp_vmem_d


def test_deepseek_v41_ced_boundary_and_engram_hbm_unblock() -> None:
    """Verify DeepSeek-V4.1 half-depth CED boundary, Engram HBM unblock, and CSA."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    tpu7x, adv, sc = advisor.resolve_chip_spec("tpu7x"), advisor.advise, scope_by_name
    half_depth = preset.num_layers // HALF_DIV
    assert preset.ced_boundary == half_depth

    raw_cfg = load_hf_snapshot_config("deepseek-v4.1-flash")
    assert "ced_boundary" not in cast("dict[str, object]", raw_cfg["text_config"])
    for ced_val in (0, EXP_CED_12):
        tc_mod = json.loads(json.dumps(raw_cfg))
        tc_mod["text_config"]["ced_boundary"] = ced_val
        assert models.parse_hf_config_profile(tc_mod).ced_boundary == ced_val
    tc_oob = json.loads(json.dumps(raw_cfg))
    tc_oob["text_config"]["ced_boundary"] = preset.num_layers
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(tc_oob)

    dec_cpu = advisor.WorkloadSpec(
        phase="decode", batch=BATCH_8, context=CONTEXT_32K, tp=1, dp=DP_8, ep=EP_8
    )
    rep_cpu = adv(preset, dec_cpu, tpu7x)
    rep_l1 = adv(preset, replace(dec_cpu, host_table_hbm_overrides=_DS_H), tpu7x)
    both_h = (*_DS_H, ("engram_l14", True))
    rep_both = adv(preset, replace(dec_cpu, host_table_hbm_overrides=both_h), tpu7x)
    assert "fusion_break" in sc(rep_cpu, "whole_step").blockers
    assert (rep_cpu.recommended_scope, sc(rep_cpu, "layer_group").ops_per_step) == (
        "layer_group",
        OP_3,
    )
    assert sc(rep_l1, "layer_group").ops_per_step == HALF_DIV
    assert (sc(rep_both, "whole_step").feasible, rep_both.recommended_scope) == (
        True,
        "whole_step",
    )
    assert (rep_both.hbm_used_gb - rep_cpu.hbm_used_gb) == pytest.approx(
        sum(t.table_bytes_total for t in preset.host_tables) / (DP_8 * BYTES_PER_GB),
        abs=HBM_TOL,
    )

    pre_full = advisor.WorkloadSpec(
        phase="prefill",
        batch=DP_8,
        isl=PREFILL_1K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        execution="full",
    )
    pre_ced = replace(pre_full, execution="ced")
    assert half_depth not in vmem.active_fusion_break_layers(preset, pre_full)
    assert half_depth in vmem.active_fusion_break_layers(preset, pre_ced)
    assert (
        sc(adv(preset, pre_ced, tpu7x), "per_op").hbm_us
        < sc(adv(preset, pre_full, tpu7x), "per_op").hbm_us
    )

    sw_ced = advisor.advise_regimes(preset, tpu7x)
    assert all(e.workload["layout_execution"] == "ced" for e in sw_ced.regimes)
    assert all(int(str(e.workload["batch"])) % DP_8 == 0 for e in sw_ced.regimes)
    full_opt = advisor.RegimeSweepOptions(base_workload=_W(execution="full"))
    sw_full = advisor.advise_regimes(preset, tpu7x, options=full_opt)
    assert sw_full.parallelism.execution == "full"
    assert all(e.workload["execution"] == "full" for e in sw_full.regimes)

    sp = preset.sparse_attn
    assert sp is not None
    capped = [
        o.max_scan_records for o in sp.index_owners if o.max_scan_records is not None
    ]
    assert capped == [ENG_CAP_16K] * ENG_OWNERS_4
    no_cap = tuple(replace(o, max_scan_records=None) for o in sp.index_owners)
    uncapped = models.finalize_model_profile(
        replace(preset, sparse_attn=replace(sp, index_owners=no_cap))
    )
    assert (
        adv(preset, dec_cpu, tpu7x).hbm_used_gb
        <= adv(uncapped, dec_cpu, tpu7x).hbm_used_gb
    )
    bad_dcp = replace(dec_cpu, context=CONTEXT_4K, tp=DCP_4, dp=2, dcp=DCP_4)
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        adv(preset, bad_dcp, tpu7x)


def _assert_minimax_msa_overrides(preset: models.ModelProfile) -> None:
    """Verify MiniMax dtype overrides, MSA block bounds, and output gate guard."""
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Unsupported weight_dtype"
    ):
        models.resolve_model_profile("minimax-m3.1-flash", weight_dtype="nvfp4")
    for exp_dt, exp_bk in (
        ("nvfp4", constants.NVFP4_BLOCK_K),
        ("mxfp4", constants.MXFP4_BLOCK_K),
        ("bf16", 0),
        ("fp8", 0),
    ):
        ov = models.resolve_model_profile("minimax-m3.1-flash", expert_dtype=exp_dt)
        assert (ov.expert_dtype, ov.expert_weight_block_k) == (exp_dt, exp_bk)

    for tag, init_b, loc_b, topk_b, exp_blocks in (
        ("msa-exceed", FORCED_10, FORCED_12, FORCED_16, FORCED_10 + FORCED_12),
        ("msa-zero-local", FORCED_4, 0, FORCED_4, FORCED_4),
    ):
        cfg = load_hf_snapshot_config("minimax-m3.1-flash")
        sp_m = cast(
            "dict[str, object]",
            cast("dict[str, object]", cfg["text_config"])["sparse_attention_config"],
        )
        bsize = _req_int(sp_m, "sparse_block_size")
        sp_m["sparse_init_block"], sp_m["sparse_local_block"] = init_b, loc_b
        sp_m["sparse_topk_blocks"] = topk_b
        parsed = models.parse_hf_config_profile(cfg, name=tag)
        assert parsed.sparse_attn is not None
        assert parsed.sparse_attn.select_tokens == exp_blocks * bsize

    cfg_gate = load_hf_snapshot_config("minimax-m3.1-flash")
    cast("dict[str, object]", cfg_gate["text_config"])["attention_output_gate"] = True
    with pytest.raises(
        models.UnsupportedArchitectureError, match="matches no validated preset"
    ):
        models.model_profile_from_hf_config(cfg_gate)
    assert preset.weight_dtype == "fp8"


def test_minimax_msa_wide_dcp_mxfp8_and_report_html() -> None:
    """Verify MiniMax MSA cap, tp_group Wide-DCP, NVFP4 block_k, and HTML surfacing."""
    preset = models.resolve_model_profile("minimax-m3.1-flash")
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    sp = preset.sparse_attn
    assert sp is not None
    assert (sp.window_tokens, sp.select_tokens) == (0, MSA_CAP_2048)
    assert (
        preset.weight_block_k,
        preset.expert_dtype,
        preset.expert_weight_block_k,
    ) == (
        constants.MXFP8_BLOCK_K,
        "nvfp4",
        constants.NVFP4_BLOCK_K,
    )
    _assert_minimax_msa_overrides(preset)

    assert vmem.dcp_divides_mesh(preset, TP_EP_8, DCP_4, 1) is True
    assert vmem.dcp_divides_mesh(preset, TP_EP_8, DCP_8, 1) is True
    assert vmem.dcp_divides_mesh(preset, TP_EP_8, DCP_16, PCP_2) is False
    assert vmem.dcp_divides_mesh(preset, TP_12, DCP_4, 1) is False
    for dcp_deg, exp_heads in ((1, 1), (2, 1), (DCP_4, 2), (DCP_8, 4)):
        got_h = vmem.wide_dcp_kv_heads_per_rank(
            preset.num_kv_heads, TP_EP_8, dcp_deg, preset.dcp_span
        )
        assert got_h == exp_heads
    tg_k = {"tp": TP_EP_8, "ep": TP_EP_8, "pcp": PCP_2, "dcp": DCP_16}
    bad_tp_group = _W(
        phase="mixed", batch=BATCH_8, isl=CONTEXT_4K, chunk_size=CHUNK_256, **tg_k
    )
    with pytest.raises(errors.MegakernelConfigError, match="dcp_not_dividing_tp"):
        advisor.advise(preset, bad_tp_group, tpu7x)

    mm_sw = advisor.advise_regimes(preset, tpu7x)
    clause = f"expert_block_k={constants.NVFP4_BLOCK_K}"
    assert clause in mm_sw.model_sources["dtypes"]
    assert clause in text_format.format_regime_table(mm_sw)
    assert clause in report.render_advisor_html(mm_sw)
    assert (
        "expert_block_k="
        not in advisor.advise_regimes("qwen3.5-397b", tpu7x).model_sources["dtypes"]
    )
    assert (
        f"expert_block_k={constants.MXFP4_BLOCK_K}"
        in advisor.advise_regimes("deepseek-v4.1-flash", tpu7x).model_sources["dtypes"]
    )

    mixed_e = next(
        e for e in mm_sw.regimes if e.label.startswith("Mixed Decode+Prefill")
    )
    mixed_wl = replace(
        specs.workload_spec_from_serialized(mixed_e.workload),
        moe_mode="masked_on_chip",
        moe_mode_explicit=False,
    )
    unp = advisor.advise(preset, mixed_wl, tpu7x)
    pin = advisor.advise(
        preset,
        replace(mixed_wl, moe_mode=unp.recommended_moe_mode, moe_mode_explicit=True),
        tpu7x,
    )
    assert scope_by_name(unp, unp.recommended_scope).moe_flop_factor == pytest.approx(
        scope_by_name(pin, pin.recommended_scope).moe_flop_factor,
        rel=0.0,
        abs=EXACT_TOL,
    )
    assert unp.per_token_vmem_bytes == pin.per_token_vmem_bytes


def test_prefill_phase_map_all_presets_succeeds() -> None:
    """Verify prefill phase-map payload renders valid cells across all presets."""
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    for slug in sorted(models.MODEL_PRESETS):
        profile = models.resolve_model_profile(slug)
        sweep = advisor.advise_regimes(profile, tpu7x)
        payload = regimes.build_phase_map_payload(
            profile,
            tpu7x,
            sweep,
            options=regimes.PhaseMapOptions(phase="prefill"),
        )
        cells = cast("list[dict[str, object]]", payload["cells"])
        assert cells
        assert any(cell.get("valid", True) is True for cell in cells)
        assert any(cell.get("recommended_scope") != "invalid" for cell in cells)
