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
"""Oracle conservation, CSA2 KV, Engram, and CED tests for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    FIXTURES_DIR,
    LOCKED_FIXTURE_FILES,
    SWIGLU_MATS,
    UNIT_BYTE_TOL,
    UNIT_DTYPES,
    UNIT_PARALLEL,
    assert_pp_stage_weight_conservation,
    load_locked_config,
    run_cli_json,
)
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    FP8_BYTES,
    FP8_UE8M0_32X32_BYTES,
    FP8_UE8M0_BYTES,
    MXFP4_BYTES,
)
from vllm_torchtpu.roofline.geometry import draft_layer_geometry
from vllm_torchtpu.roofline.hf_loader import audit_hf_config
from vllm_torchtpu.roofline.memory import kv_bytes_per_core_parts
from vllm_torchtpu.roofline.modules import (
    _ced_replay_shape,
    _merge_module_costs,
    host_table_elem_bytes,
    pass_costs,
)
from vllm_torchtpu.roofline.partition import (
    _pp_handoff_mods,
    _stage_handoff_shape,
    combine_modules,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.step import unpadded_strict_resource_buckets_with_pcie

_DSV41_FIXTURE = FIXTURES_DIR / "deepseek_v4_1_flash.json"
_GIB = float(1024**3)

# Ground-truth structural constants from deepseek-ai/DeepSeek-V4.1-Flash config.json.
_TRUNK_LAYERS = 40
_HIDDEN_SIZE = 5120
_VOCAB_SIZE = 129_280
_NUM_HEADS = 64
_HEAD_DIM = 512
_Q_LORA_RANK = 1280
_O_LORA_RANK = 1024
_O_GROUPS = 8
_MOE_INTER = 2304
_ROUTED_EXPERTS = 384
_SHARED_EXPERTS = 1
_TOP_K = 6
_INDEX_HEADS = 32
_INDEX_HEAD_DIM = 128
_INDEX_TOPK = 512
_SLIDING_WINDOW = 128
_HC_MULT = 4

_KV_SOURCE_LAYERS = (2, 8, 14, 20)
_INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
# config.json compress_ratios at the source layers (ratio r keeps ctx / r records).
_KV_SOURCE_RATIOS = (2.0, 2.0, 2.0, 1.0)
_INDEX_SOURCE_RATIOS = (2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
_CANDIDATE_SCAN_CAP = 2048 * 8
_CED_BOUNDARY = 20
_CSA2_INDEX_RECORD_BYTES = 132.0
_CSA2_ALIGNED_LATENT_BYTES = 640.0
_CSA2_SWA_BYTES_PER_TOK = float(_HEAD_DIM) * BF16_BYTES

_ENGRAM_LAYER_IDS = (1, 14)
_ENGRAM_ROWS_L1 = 384_006_168
_ENGRAM_ROWS_L14 = 384_016_682
_ENGRAM_HEAD_DIM = 256
_ENGRAM_N_HEADS = 8
_ENGRAM_NGRAM_ORDERS = 3
_ENGRAM_PROJ_WIDTH = _ENGRAM_NGRAM_ORDERS * _ENGRAM_N_HEADS * _ENGRAM_HEAD_DIM
_ENGRAM_H2D_PER_LAYER_BYTES = float(_ENGRAM_PROJ_WIDTH) * FP8_UE8M0_BYTES
_ENGRAM_TOTAL_H2D_BYTES = 2.0 * _ENGRAM_H2D_PER_LAYER_BYTES
_ENGRAM_DENSE_PROJ_PER_LAYER = (_HC_MULT + 1) * _HIDDEN_SIZE * _ENGRAM_PROJ_WIDTH
_ENGRAM_HOST_GIB_EXPECTED = 188.833
_ENGRAM_FIRST_RANK_GIB_EXPECTED = 11.802
_HOST_GIB_TOL = 0.002

_DRAFT_LAYERS = 3
_DRAFT_EXPERTS = 128
_DRAFT_TOP_K = 3
_DRAFT_BLOCK_SIZE = 5
_DRAFT_FC_IN_MULT = 3
_DRAFT_MARKOV_RANK = 256

_DP_LOCAL_RANKS = 8
_KV_TEST_CONTEXT = 2048
_KV_READ_CONTEXT = 65536
_KV_READ_BATCH = 4
_ALT_INDEX_HEAD_DIM = 64
_ALT_INDEX_RECORD_BYTES = 68.0
_ALT_O_LORA_RANK = 512
_UE8M0_BLOCK_SIDE = 32.0
_CED_SHORT_PREFILL = 64
_CED_MED_PREFILL = 4096
_CED_LONG_PREFILL = 8192
_PP4_BOUNDARIES = ((0, 10), (10, 20), (20, 30), (30, 40))

_NON_CSA2_LOCKED_FIXTURES: list[str] = [
    fixture_name
    for fixture_name in LOCKED_FIXTURE_FILES
    if "csa2"
    not in rf.SUPPORTED_MODELS[
        rf.resolve_model_identity(load_locked_config(fixture_name)).canonical_id
    ].allowed_layer_kinds
]


def _expected_csa2_layer_elems() -> float:
    """Return exact per-layer CSA2 attention weight elements (wq_a/b, wkv, wo_a/b)."""
    wq_a = _Q_LORA_RANK * _HIDDEN_SIZE
    wq_b = _NUM_HEADS * _HEAD_DIM * _Q_LORA_RANK
    wkv = _HEAD_DIM * _HIDDEN_SIZE
    wo_a = (_O_GROUPS * _O_LORA_RANK) * ((_NUM_HEADS // _O_GROUPS) * _HEAD_DIM)
    wo_b = _HIDDEN_SIZE * (_O_GROUPS * _O_LORA_RANK)
    return float(wq_a + wq_b + wkv + wo_a + wo_b)


def _expected_indexer_layer_elems() -> float:
    """Return exact per-layer DSA indexer weight elements."""
    return float(
        _Q_LORA_RANK * _INDEX_HEADS * _INDEX_HEAD_DIM
        + _HIDDEN_SIZE * _INDEX_HEAD_DIM
        + _HIDDEN_SIZE * _INDEX_HEADS
    )


def _assert_dsv41_specs(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
) -> None:
    """Verify CSA2 sparse attention, Engram host tables, and DSpark draft specs."""
    assert geometry.model_id == "deepseek_v41"
    assert geometry.num_layers == _TRUNK_LAYERS
    assert geometry.layer_types == ("csa2",) * _TRUNK_LAYERS
    assert len(geometry.compress_ratios) == _TRUNK_LAYERS
    assert dtypes.w_dense == pytest.approx(
        FP8_BYTES + FP8_BYTES / (_UE8M0_BLOCK_SIDE * _UE8M0_BLOCK_SIDE)
    )
    assert dtypes.w_dense == pytest.approx(FP8_UE8M0_32X32_BYTES)
    assert dtypes.w_expert == pytest.approx(MXFP4_BYTES)
    assert dtypes.lm_head == pytest.approx(BF16_BYTES)
    assert dtypes.act == "a8"

    sparse = geometry.sparse_attn
    assert sparse is not None
    assert sparse.kind == "csa2"
    assert sparse.kv_source_layer_ids == _KV_SOURCE_LAYERS
    assert sparse.index_source_layer_ids == _INDEX_SOURCE_LAYERS
    assert sparse.candidate_scan_cap == _CANDIDATE_SCAN_CAP
    assert sparse.index_record_bytes == pytest.approx(_CSA2_INDEX_RECORD_BYTES)
    assert sparse.ced_boundary == _CED_BOUNDARY
    assert sparse.swa_bytes_per_tok == pytest.approx(_CSA2_SWA_BYTES_PER_TOK)
    assert sparse.o_lora_rank == _O_LORA_RANK
    assert sparse.o_groups == _O_GROUPS

    assert len(geometry.host_tables) == len(_ENGRAM_LAYER_IDS)
    expected_rows = (_ENGRAM_ROWS_L1, _ENGRAM_ROWS_L14)
    for spec, layer_id, rows in zip(
        geometry.host_tables, _ENGRAM_LAYER_IDS, expected_rows, strict=True
    ):
        assert spec.layer_ids == (layer_id,)
        assert spec.elem_count == rows * _ENGRAM_HEAD_DIM
        assert spec.shard_axis == "dp_local"
        assert spec.default_hbm_resident is False
        assert spec.h2d_bytes_per_tok == pytest.approx(_ENGRAM_H2D_PER_LAYER_BYTES)
        assert spec.dense_proj_params == _ENGRAM_DENSE_PROJ_PER_LAYER
    total_h2d = sum(spec.h2d_bytes_per_tok for spec in geometry.host_tables)
    assert total_h2d == pytest.approx(_ENGRAM_TOTAL_H2D_BYTES)

    draft = geometry.draft
    assert draft is not None
    assert draft.kind == "dspark"
    assert draft.num_layers == _DRAFT_LAYERS
    assert draft.layer_kind == "csa2"
    assert draft.num_experts == _DRAFT_EXPERTS
    assert draft.top_k == _DRAFT_TOP_K
    assert draft.block_size == _DRAFT_BLOCK_SIZE
    assert draft.fc_in_mult == _DRAFT_FC_IN_MULT
    assert draft.markov_rank == _DRAFT_MARKOV_RANK


def _assert_dsv41_param_and_engram_conservation(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
) -> None:
    """Verify exact oracle parameter sums, Engram GiB totals, and unit conservation."""
    params = rf.param_counts(geometry)
    csa2_layer = _expected_csa2_layer_elems()
    idx_layer = _expected_indexer_layer_elems()
    exp_mat = float(SWIGLU_MATS * _MOE_INTER * _HIDDEN_SIZE)

    expected_main_attn = float(_TRUNK_LAYERS) * csa2_layer + (
        float(len(_INDEX_SOURCE_LAYERS)) * idx_layer
    )
    expected_main_routed = float(_TRUNK_LAYERS * _ROUTED_EXPERTS) * exp_mat
    expected_main_shared = float(_TRUNK_LAYERS * _SHARED_EXPERTS) * exp_mat
    expected_embed = float(_VOCAB_SIZE * _HIDDEN_SIZE)
    expected_engram_elems = float(
        (_ENGRAM_ROWS_L1 + _ENGRAM_ROWS_L14) * _ENGRAM_HEAD_DIM
    )
    expected_engram_proj = float(2 * _ENGRAM_DENSE_PROJ_PER_LAYER)
    expected_mtp = (
        float(_DRAFT_LAYERS) * csa2_layer
        + float(_DRAFT_LAYERS * _DRAFT_EXPERTS) * exp_mat
        + float(_DRAFT_LAYERS * _SHARED_EXPERTS) * exp_mat
        + float(_DRAFT_LAYERS * _DRAFT_EXPERTS * _HIDDEN_SIZE)
        + float(_DRAFT_LAYERS * (_HC_MULT**2) * _HIDDEN_SIZE)
        + float(_DRAFT_FC_IN_MULT * _HIDDEN_SIZE * _HIDDEN_SIZE)
        + float(2 * _VOCAB_SIZE * _DRAFT_MARKOV_RANK)
    )

    assert params.attention == pytest.approx(expected_main_attn)
    assert params.moe_routed_ffn == pytest.approx(expected_main_routed)
    assert params.moe_shared_ffn == pytest.approx(expected_main_shared)
    assert params.embedding == pytest.approx(expected_embed)
    assert params.lm_head == pytest.approx(expected_embed)
    assert params.host_tables == pytest.approx(
        expected_engram_elems + expected_engram_proj
    )
    assert params.mtp == pytest.approx(expected_mtp)

    # Aggregate checkpoint totals match manifest oracle (within omitted norms/scales).
    trunk_with_engram_proj = params.total_params - params.mtp - expected_engram_elems
    trunk_plus_engram = params.total_params - params.mtp
    inactive_trunk = float(_TRUNK_LAYERS * (_ROUTED_EXPERTS - _TOP_K)) * exp_mat
    trunk_active_excl_embed = trunk_with_engram_proj - inactive_trunk - expected_embed
    assert trunk_with_engram_proj / 1e9 == pytest.approx(551.83, abs=0.1)
    assert trunk_plus_engram / 1e9 == pytest.approx(748.44, abs=0.1)
    assert params.total_params / 1e9 == pytest.approx(762.67, abs=0.1)
    assert trunk_active_excl_embed / 1e9 == pytest.approx(16.08, abs=0.1)

    # Exact unit-dtype parameter conservation across all host-table residency modes.
    for residency in ("auto", "hbm", "host", "first"):
        offloaded = rf.offloaded_host_table_params(geometry, residency)
        unit_hbm = rf.hbm_breakdown_per_core_bytes(
            geometry,
            UNIT_DTYPES,
            UNIT_PARALLEL,
            rf.SeqKvLayout(0, 0, host_table_residency=residency),
            chip=chip,
        )
        assert abs((params.total_params - offloaded) - unit_hbm.weights) <= (
            UNIT_BYTE_TOL
        )

    # Engram physical HBM footprint: 188.833 GiB total, 11.802 GiB/rank under first.
    hbm_all = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        UNIT_PARALLEL,
        rf.SeqKvLayout(0, 0, host_table_residency="hbm"),
        chip=chip,
    )
    hbm_host = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        UNIT_PARALLEL,
        rf.SeqKvLayout(0, 0, host_table_residency="host"),
        chip=chip,
    )
    engram_total_gib = (hbm_all.weights - hbm_host.weights) / _GIB
    assert engram_total_gib == pytest.approx(
        _ENGRAM_HOST_GIB_EXPECTED, abs=_HOST_GIB_TOL
    )

    parallel_dp8 = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    hbm_first_dp8 = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel_dp8,
        rf.SeqKvLayout(0, 0, host_table_residency="first"),
        chip=chip,
    )
    hbm_host_dp8 = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel_dp8,
        rf.SeqKvLayout(0, 0, host_table_residency="host"),
        chip=chip,
    )
    engram_first_rank_gib = (hbm_first_dp8.weights - hbm_host_dp8.weights) / _GIB
    assert engram_first_rank_gib == pytest.approx(
        _ENGRAM_FIRST_RANK_GIB_EXPECTED, abs=_HOST_GIB_TOL
    )


def _assert_dsv41_kv_and_ced_soundness(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
) -> None:
    """Verify CSA2 KV bytes (640B/r latent + 132B/r idx + 1024B SWA) and CED."""
    fp8_kv_dtypes = replace(dtypes, kv=FP8_BYTES, kv_dtype="fp8")
    parallel_dp8 = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    kv_lin, kv_fix = kv_bytes_per_core_parts(
        geometry,
        fp8_kv_dtypes,
        parallel_dp8,
        _KV_TEST_CONTEXT,
        physical=True,
        include_mtp_kv=True,
        chip=chip,
    )
    kv_lin_no_draft, kv_fix_no_draft = kv_bytes_per_core_parts(
        geometry,
        fp8_kv_dtypes,
        parallel_dp8,
        _KV_TEST_CONTEXT,
        physical=True,
        include_mtp_kv=False,
        chip=chip,
    )
    # 2.5 * 640 + 6.5 * 132 = 2458 B/token (3616 without compress_ratios scaling).
    expected_lin = sum(
        _CSA2_ALIGNED_LATENT_BYTES / ratio for ratio in _KV_SOURCE_RATIOS
    ) + sum(_CSA2_INDEX_RECORD_BYTES / ratio for ratio in _INDEX_SOURCE_RATIOS)
    expected_fix = (
        float(_TRUNK_LAYERS + _DRAFT_LAYERS)
        * float(_SLIDING_WINDOW)
        * _CSA2_SWA_BYTES_PER_TOK
    )
    assert kv_lin == pytest.approx(expected_lin)
    assert kv_fix == pytest.approx(expected_fix)
    assert kv_lin_no_draft == pytest.approx(expected_lin)
    assert kv_fix_no_draft == pytest.approx(
        float(_TRUNK_LAYERS) * float(_SLIDING_WINDOW) * _CSA2_SWA_BYTES_PER_TOK
    )

    # Decode KV read bytes charge full CSA2 latent + scan + SWA (no ratio scaling).
    mla_step = next(
        mod
        for mod in pass_costs(
            geometry,
            parallel_dp8,
            rf.StepShape(batch=_KV_READ_BATCH, context=_KV_READ_CONTEXT),
            fp8_kv_dtypes,
            chip=chip,
        )
        if mod.name == "mla"
    )
    mla_zero = next(
        mod
        for mod in pass_costs(
            geometry,
            parallel_dp8,
            rf.StepShape(batch=0, rows_per_seq=0, context=0),
            fp8_kv_dtypes,
            chip=chip,
        )
        if mod.name == "mla"
    )
    expected_decode_kv_read = (
        float(
            len(_KV_SOURCE_LAYERS) * _KV_READ_BATCH * min(_KV_READ_CONTEXT, _INDEX_TOPK)
        )
        * _CSA2_ALIGNED_LATENT_BYTES
        + float(
            len(_INDEX_SOURCE_LAYERS)
            * _KV_READ_BATCH
            * min(_KV_READ_CONTEXT, _CANDIDATE_SCAN_CAP)
        )
        * _CSA2_INDEX_RECORD_BYTES
        + float(_TRUNK_LAYERS * _KV_READ_BATCH * min(_KV_READ_CONTEXT, _SLIDING_WINDOW))
        * _CSA2_SWA_BYTES_PER_TOK
    )
    assert (mla_step.hbm_bytes - mla_zero.hbm_bytes) == pytest.approx(
        expected_decode_kv_read
    )

    floor_options = rf.FloorOptions(dtypes=fp8_kv_dtypes)
    # Pure decode is invariant under execution="ced".
    dec_full = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(batch=4, context=_KV_TEST_CONTEXT, execution="full"),
        floor_options,
    )
    dec_ced = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(batch=4, context=_KV_TEST_CONTEXT, execution="ced"),
        floor_options,
    )
    assert dec_ced.hard_floor_s == pytest.approx(dec_full.hard_floor_s)

    # Short prefill <= sliding_window is invariant under CED.
    short_full = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_SHORT_PREFILL, execution="full"
        ),
        floor_options,
    )
    short_ced = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_SHORT_PREFILL, execution="ced"
        ),
        floor_options,
    )
    assert short_ced.hard_floor_s == pytest.approx(short_full.hard_floor_s)

    # Long prefill > sliding_window strictly lowers CED floor and scales monotonically.
    med_ced = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_MED_PREFILL, execution="ced"
        ),
        floor_options,
    )
    long_full = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_LONG_PREFILL, execution="full"
        ),
        floor_options,
    )
    long_ced = rf.step_floor(
        geometry,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_LONG_PREFILL, execution="ced"
        ),
        floor_options,
    )
    assert 0.0 < med_ced.hard_floor_s < long_ced.hard_floor_s < long_full.hard_floor_s
    assert long_ced.serial_estimate_s < long_full.serial_estimate_s

    # Post-boundary stage (layers 20..39) stays invariant across prefill lengths >= SWA.
    post_stage = stage_slice_geometry(geometry, _CED_BOUNDARY, _TRUNK_LAYERS)
    assert post_stage.sparse_attn is not None
    assert post_stage.sparse_attn.ced_post_only is True
    post_med = rf.step_floor(
        post_stage,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_MED_PREFILL, execution="ced"
        ),
        floor_options,
    )
    post_long = rf.step_floor(
        post_stage,
        chip,
        parallel_dp8,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_CED_LONG_PREFILL, execution="ced"
        ),
        floor_options,
    )
    assert post_med.hard_floor_s == pytest.approx(post_long.hard_floor_s)


def test_deepseek_v41_flash_oracle_and_ced_soundness() -> None:
    """Verify DeepSeek-V4.1 oracle params, Engram, KV, CED, and index_head_dim."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = rf.dtypes_from_hf_config(raw_cfg)
    chip = rf.CHIPS["tpu7x"]

    _assert_dsv41_specs(geometry, dtypes)
    _assert_dsv41_param_and_engram_conservation(geometry, dtypes, chip)
    _assert_dsv41_kv_and_ced_soundness(geometry, dtypes, chip)

    # Non-128 index_head_dim computes CSA2 index_record_bytes dynamically.
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    alt_cfg = {
        **raw_cfg,
        "text_config": {
            **dict(raw_text),
            "index_head_dim": _ALT_INDEX_HEAD_DIM,
        },
    }
    alt_geom = rf.from_hf_config(alt_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    assert alt_geom.sparse_attn is not None
    assert alt_geom.sparse_attn.index_record_bytes == pytest.approx(
        _ALT_INDEX_RECORD_BYTES
    )


def test_deepseek_v41_pp_slicing_and_spec_cycle_invariants() -> None:
    """Verify PP4 stage conservation (zero-KV stage) and DSpark spec-cycle bounds."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg)
    dtypes = replace(rf.dtypes_from_hf_config(raw_cfg), kv=FP8_BYTES, kv_dtype="fp8")
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")

    stages = [
        stage_slice_geometry(geometry, start, end) for start, end in _PP4_BOUNDARIES
    ]
    # Stage 3 (layers 30..39) holds zero KV sources and owns the DSpark draft module.
    assert stages[-1].sparse_attn is not None
    assert stages[-1].sparse_attn.kv_source_layer_ids == ()
    assert stages[-1].sparse_attn.index_source_layer_ids == (2, 6)
    assert all(stage.draft is None for stage in stages[:-1])
    assert stages[-1].draft == geometry.draft

    for residency in ("auto", "hbm", "host", "first"):
        layout = rf.SeqKvLayout(
            1,
            _KV_TEST_CONTEXT,
            physical_kv_layout=True,
            host_table_residency=residency,
        )
        assert_pp_stage_weight_conservation(
            geometry, stages, dtypes, parallel, layout, chip=chip
        )

    # Speculative DSpark cycle (spec_k=5): PCIe H2D stays out of hard_floor_s.
    floor_options = rf.FloorOptions(dtypes=dtypes)
    floor_host = rf.spec_cycle_floor(
        geometry,
        chip,
        parallel,
        rf.SpecShape(
            batch=4,
            context=_KV_TEST_CONTEXT,
            spec_k=_DRAFT_BLOCK_SIZE,
            execution="ced",
            host_table_residency="host",
        ),
        floor_options,
    )
    floor_first = rf.spec_cycle_floor(
        geometry,
        chip,
        parallel,
        rf.SpecShape(
            batch=4,
            context=_KV_TEST_CONTEXT,
            spec_k=_DRAFT_BLOCK_SIZE,
            execution="ced",
            host_table_residency="first",
        ),
        floor_options,
    )
    assert floor_host.pcie_s > floor_first.pcie_s > 0.0
    assert floor_host.hard_floor_s <= floor_first.hard_floor_s
    assert (
        floor_host.hard_floor_s
        <= floor_host.envelope_floor_s
        <= floor_host.serial_estimate_s
    )
    assert (
        floor_first.hard_floor_s
        <= floor_first.envelope_floor_s
        <= floor_first.serial_estimate_s
    )


@pytest.mark.parametrize("fixture_name", _NON_CSA2_LOCKED_FIXTURES)
def test_non_csa2_models_reject_csa2_sparse_attention_keys(
    fixture_name: str,
) -> None:
    """Verify non-CSA2 locked models fail closed when CSA2 keys appear."""
    cfg = load_locked_config(fixture_name)
    text_target = cfg.get("text_config")
    target = text_target if isinstance(text_target, dict) else cfg
    target["index_source_layer_ids"] = [0]
    target["o_lora_rank"] = _ALT_O_LORA_RANK

    with pytest.raises(rf.UnsupportedArchitectureError, match="CSA2"):
        rf.supports(cfg)
    with pytest.raises(rf.UnsupportedArchitectureError, match="CSA2"):
        rf.from_hf_config(cfg)
    audit = audit_hf_config(cfg)
    assert audit.onboarding_tier == "tier2_primitive_needed"
    assert audit.geometry is None
    assert any("CSA2" in reason for reason in audit.blocking_reasons)


@pytest.mark.parametrize(
    ("overrides", "match_pattern"),
    [
        ({"kv_source_layer_ids": [40]}, "kv_source_layer_ids"),
        ({"index_source_layer_ids": [-1]}, "index_source_layer_ids"),
        ({"engram_layer_ids": [40]}, "engram_layer_ids"),
        ({"candidate_source_layer_id": 40}, "candidate_source_layer_id"),
        ({"engram_num_embeddings": [1000]}, "engram_num_embeddings"),
        ({"engram_head_dim": 0, "engram_n_heads": 0}, "engram_head_dim"),
        (
            {"compress_ratios": [-1.0] + [1.0] * (_TRUNK_LAYERS - 1)},
            "compress_ratios",
        ),
        ({"dspark_target_layer_ids": [_TRUNK_LAYERS]}, "dspark_target_layer_ids"),
        ({"dspark_target_layer_ids": [-1]}, "dspark_target_layer_ids"),
        ({"dspark_target_layer_ids": [37, 37]}, "dspark_target_layer_ids"),
        ({"dspark_target_layer_ids": []}, "dspark_target_layer_ids"),
        ({"dspark_target_layer_ids": "bad"}, "dspark_target_layer_ids"),
        ({"dspark_block_size": 0}, "dspark_block_size"),
        ({"dspark_block_size": -2}, "dspark_block_size"),
        (
            {"dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 0},
            "dspark_num_experts_per_tok",
        ),
        (
            {"dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": -1},
            "dspark_num_experts_per_tok",
        ),
        ({"engram_layer_ids": "bad"}, "engram_layer_ids"),
        ({"o_groups": 0}, "o_groups"),
        ({"o_groups": -1}, "o_groups"),
        ({"engram_max_ngram_size": 1}, "engram_max_ngram_size"),
        ({"engram_max_ngram_size": 0}, "engram_max_ngram_size"),
        ({"candidate_topk_blocks": 0}, "candidate_topk_blocks"),
        ({"dspark_markov_rank": -4}, "dspark_markov_rank"),
    ],
)
def test_deepseek_v41_fail_closed_csa2_engram_and_dspark_validation(
    overrides: dict[str, object],
    match_pattern: str,
) -> None:
    """Verify DeepSeek-V4.1 rejects invalid CSA2, Engram, and inline DSpark fields."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    bad_text = {**dict(raw_text), **overrides}
    bad_cfg = {**raw_cfg, "text_config": bad_text}
    with pytest.raises(ValueError, match=match_pattern):
        rf.from_hf_config(bad_cfg)


def test_engram_host_table_bytes_invariant_to_weight_dtype_override() -> None:
    """Verify Engram host-table bytes stay fixed under --weight-dtype overrides."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg)
    dtypes = rf.dtypes_from_hf_config(raw_cfg)
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=8, ep=8, moe="ep", ranks_per_chip=chip.cores_per_chip)
    engram_tables = tuple(
        table for table in geometry.host_tables if table.name.startswith("engram_")
    )
    assert engram_tables
    bf16_dtypes = replace(dtypes, w_dense=2.0)
    fp8_dtypes = replace(dtypes, w_dense=1.0)
    for table in engram_tables:
        assert host_table_elem_bytes(table, bf16_dtypes) == pytest.approx(
            host_table_elem_bytes(table, dtypes)
        )
        assert host_table_elem_bytes(table, fp8_dtypes) == pytest.approx(
            host_table_elem_bytes(table, dtypes)
        )
        assert host_table_elem_bytes(table, UNIT_DTYPES) == pytest.approx(1.0)
    bd_host = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel,
        rf.SeqKvLayout(seqs_per_dp=1, context=1024, host_table_residency="host"),
        chip=chip,
    )
    bd_first = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel,
        rf.SeqKvLayout(seqs_per_dp=1, context=1024, host_table_residency="first"),
        chip=chip,
    )
    bd_hbm = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel,
        rf.SeqKvLayout(seqs_per_dp=1, context=1024, host_table_residency="hbm"),
        chip=chip,
    )
    expected_engram_hbm = sum(
        float(t.elem_count) * host_table_elem_bytes(t, dtypes) / float(parallel.tp)
        for t in engram_tables
    )
    assert (bd_hbm.weights - bd_host.weights) == pytest.approx(expected_engram_hbm)
    assert bd_host.weights < bd_first.weights < bd_hbm.weights


def test_deepseek_v41_cli_ced_and_first_residency_solve_differences(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --execution ced and --host-table-residency first change CLI outputs."""
    base_args = [
        "solve",
        "--config",
        str(_DSV41_FIXTURE),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "16",
        "--concurrency",
        "1",
    ]
    base_payload = run_cli_json(capsys, base_args)
    ced_payload = run_cli_json(capsys, [*base_args, "--execution", "ced"])
    first_payload = run_cli_json(
        capsys, [*base_args, "--host-table-residency", "first"]
    )
    assert isinstance(base_payload, dict)
    assert isinstance(ced_payload, dict)
    assert isinstance(first_payload, dict)

    assert (
        ced_payload["recommended"]["est_ttft_ms"]
        < base_payload["recommended"]["est_ttft_ms"]
    )
    assert (
        first_payload["recommended"]["decode_pool"]["hbm_used_gb"]
        > base_payload["recommended"]["decode_pool"]["hbm_used_gb"]
    )
    ced_flags = {
        entry["flag"]: entry["value"]
        for entry in ced_payload["provenance"]["supplied_values"]
    }
    first_flags = {
        entry["flag"]: entry["value"]
        for entry in first_payload["provenance"]["supplied_values"]
    }
    assert ced_flags["--execution"] == "ced"
    assert first_flags["--host-table-residency"] == "first"


def test_deepseek_v41_dspark_swa_only_prefill_cap_uses_sliding_window() -> None:
    """Verify swa_only_csa2 draft prefill caps causal pairs at sliding_window."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = rf.dtypes_from_hf_config(raw_cfg)
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=8, ep=8, moe="ep", ranks_per_chip=chip.cores_per_chip)
    draft_geom = draft_layer_geometry(geometry)
    assert draft_geom.sparse_attn is not None
    assert draft_geom.sparse_attn.swa_only_csa2 is True

    prefill_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_CED_MED_PREFILL
    )
    draft_mods = {
        mod.name: mod
        for mod in pass_costs(draft_geom, parallel, prefill_shape, dtypes, chip=chip)
    }
    sw_equiv_geom = replace(draft_geom, index_topk=_SLIDING_WINDOW)
    sw_equiv_mods = {
        mod.name: mod
        for mod in pass_costs(sw_equiv_geom, parallel, prefill_shape, dtypes, chip=chip)
    }
    non_swa_geom = replace(
        draft_geom,
        sparse_attn=replace(draft_geom.sparse_attn, swa_only_csa2=False),
    )
    non_swa_mods = {
        mod.name: mod
        for mod in pass_costs(non_swa_geom, parallel, prefill_shape, dtypes, chip=chip)
    }
    assert draft_mods["mla"].bf16_flops == pytest.approx(
        sw_equiv_mods["mla"].bf16_flops
    )
    assert non_swa_mods["mla"].bf16_flops > 3.0 * draft_mods["mla"].bf16_flops


@pytest.mark.parametrize(
    ("overrides", "match_pattern"),
    [
        ({"kv_source_layer_ids": [2, 2]}, "Duplicate kv_source_layer_ids"),
        ({"index_source_layer_ids": [2, 2]}, "Duplicate index_source_layer_ids"),
        (
            {"engram_layer_ids": [1, 1], "engram_num_embeddings": [1000, 1000]},
            "Duplicate engram_layer_ids",
        ),
        (
            {"dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 200},
            "dspark_num_experts_per_tok",
        ),
        (
            {"dspark_n_routed_experts": 0, "dspark_num_experts_per_tok": 3},
            "dspark_num_experts_per_tok",
        ),
        ({"index_topk": -1}, "index_topk"),
    ],
)
def test_deepseek_v41_fail_closed_u39_duplicates_topk_and_dspark_bounds(
    overrides: dict[str, object],
    match_pattern: str,
) -> None:
    """Verify U-39 rejects duplicate layer IDs, top_k > experts, and index_topk < 0."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    bad_cfg = {**raw_cfg, "text_config": {**dict(raw_text), **overrides}}
    with pytest.raises(ValueError, match=match_pattern):
        rf.from_hf_config(bad_cfg)
    if "index_topk" in overrides:
        with pytest.raises(ValueError, match=match_pattern):
            rf.supports(bad_cfg)


def test_deepseek_v41_pp10_ced_stage_cache_parity() -> None:
    """Verify DeepSeek-V4.1 PP=10 CED stage cache preserves boundary handoff (U-15)."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = replace(rf.dtypes_from_hf_config(raw_cfg), kv=FP8_BYTES, kv_dtype="fp8")
    chip = rf.CHIPS["tpu7x"]
    pp10 = 10
    pp_part = (4,) * pp10
    parallel = rf.Parallel(tp=2, pp=pp10, ranks_per_chip=chip.cores_per_chip)
    ced_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=_CED_MED_PREFILL,
        prefix_hit_rate=0.5,
        execution="ced",
    )
    opts = rf.FloorOptions(dtypes=dtypes)
    cached_sum = scale_pp_stage_floor(
        geometry, chip, parallel, (ced_shape, opts), pp_part, reduce="sum"
    )

    # Independent uncached stage-by-stage sum across all 10 stages.
    par_stage = replace(parallel, pp=1)
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0
    pos = 0
    direct_ici = 0.0
    direct_serial = 0.0
    for idx, count in enumerate(pp_part):
        stage_geom = stage_slice_geometry(geometry, pos, pos + count)
        is_first = idx == 0
        is_last = idx == pp10 - 1
        mods = [
            mod
            for mod in pass_costs(
                stage_geom,
                par_stage,
                ced_shape,
                dtypes,
                mxu_m_tile=chip.mxu_m_tile,
                mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
                mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
                activation_model=opts.activation_model,
                fp8_to_bf16_ratio=fp8_ratio,
                chip=chip,
            )
            if (mod.name != "embed" or is_first) and (mod.name != "lm_head" or is_last)
        ]
        if is_last:
            mods.extend(
                rf.step.prefill_draft_modules(geometry, chip, parallel, ced_shape, opts)
            )
        else:
            handoff_shape = _stage_handoff_shape(stage_geom, ced_shape)
            mods.extend(_pp_handoff_mods(stage_geom, chip, parallel, handoff_shape))
        sf = combine_modules(
            tuple(mods), chip, opts.collective_latency_s, parallel=parallel
        )
        direct_ici += sf.ici_s
        direct_serial += sf.serial_estimate_s
        pos += count

    assert cached_sum.ici_s == pytest.approx(direct_ici, rel=1e-9)
    assert cached_sum.serial_estimate_s == pytest.approx(direct_serial, rel=1e-9)


def test_deepseek_v41_csa2_kv_bytes_scale_by_compress_ratio_and_pp_slices() -> None:
    """Verify CSA2 KV records scale by 1/compress_ratio, survive PP4, and fall back."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = replace(rf.dtypes_from_hf_config(raw_cfg), kv=FP8_BYTES, kv_dtype="fp8")
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    ratios = geometry.compress_ratios
    assert tuple(ratios[i] for i in _KV_SOURCE_LAYERS) == _KV_SOURCE_RATIOS
    assert tuple(ratios[i] for i in _INDEX_SOURCE_LAYERS) == _INDEX_SOURCE_RATIOS

    def linear(geom: rf.ModelGeometry, *, physical: bool = True) -> float:
        lin, _ = kv_bytes_per_core_parts(
            geom,
            dtypes,
            parallel,
            _KV_TEST_CONTEXT,
            physical=physical,
            include_mtp_kv=False,
            chip=chip,
        )
        return lin

    kv_weight = sum(1.0 / ratio for ratio in _KV_SOURCE_RATIOS)
    full_lin = linear(geometry)
    assert full_lin == pytest.approx(
        kv_weight * _CSA2_ALIGNED_LATENT_BYTES
        + sum(_CSA2_INDEX_RECORD_BYTES / ratio for ratio in _INDEX_SOURCE_RATIOS)
    )
    # Missing compress_ratios falls back to 1.0 per source layer (unscaled bytes).
    unscaled = replace(geometry, compress_ratios=())
    assert linear(unscaled) == pytest.approx(
        len(_KV_SOURCE_LAYERS) * _CSA2_ALIGNED_LATENT_BYTES
        + len(_INDEX_SOURCE_LAYERS) * _CSA2_INDEX_RECORD_BYTES
    )
    # Latent alignment padding (physical - minimal) scales by the same KV weight.
    assert full_lin - linear(geometry, physical=False) == pytest.approx(
        (linear(unscaled) - linear(unscaled, physical=False))
        * kv_weight
        / len(_KV_SOURCE_LAYERS)
    )
    # Ratios follow count_layer_types (0 <= r <= 1 is a retention fraction): source
    # layer 2 (r = 2, weight 0.5) stores nothing at r = 0 and the same at r = 0.5.
    for ratio_at_first, weight in ((0.0, 0.0), (0.5, 0.5)):
        swapped = replace(
            geometry,
            compress_ratios=tuple(
                ratio_at_first if layer_id == _KV_SOURCE_LAYERS[0] else ratio
                for layer_id, ratio in enumerate(ratios)
            ),
        )
        assert linear(swapped) == pytest.approx(
            full_lin
            + (weight - 0.5) * (_CSA2_ALIGNED_LATENT_BYTES + _CSA2_INDEX_RECORD_BYTES)
        )

    # PP4 slices keep each rebased source id aligned with its compress ratio.
    stages = [
        stage_slice_geometry(geometry, start, end) for start, end in _PP4_BOUNDARIES
    ]
    for (start, _), stage in zip(_PP4_BOUNDARIES, stages, strict=True):
        assert stage.sparse_attn is not None
        for ids in (
            stage.sparse_attn.kv_source_layer_ids,
            stage.sparse_attn.index_source_layer_ids,
        ):
            assert tuple(stage.compress_ratios[i] for i in ids) == tuple(
                ratios[i + start] for i in ids
            )
    assert sum(linear(stage) for stage in stages) == pytest.approx(full_lin)


def test_deepseek_v41_ced_non_final_prefill_chunk_runs_encoder_only() -> None:
    """Verify non-final CED chunks: encoder on every row, decoder on decode rows."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = replace(rf.dtypes_from_hf_config(raw_cfg), kv=FP8_BYTES, kv_dtype="fp8")
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    encoder = stage_slice_geometry(geometry, 0, _CED_BOUNDARY)
    decoder = stage_slice_geometry(geometry, _CED_BOUNDARY, _TRUNK_LAYERS)

    def costs(
        geom: rf.ModelGeometry, shape: rf.StepShape, drop: str = ""
    ) -> tuple[rf.ModuleCost, ...]:
        return tuple(
            m
            for m in pass_costs(geom, parallel, shape, dtypes, chip=chip)
            if m.name != drop
        )

    pure = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=_CED_MED_PREFILL,
        execution="ced",
        ced_prefill_final=False,
    )
    # Pure non-final chunk: encoder layers on the whole chunk; no decoder, no lm_head.
    assert costs(geometry, pure) == costs(
        encoder, replace(pure, execution="full"), "lm_head"
    )
    # Zero-weight unpadded HBM subtracts only the encoder weights this chunk loads.
    zero_w = rf.UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True)
    hbm_zero_w = unpadded_strict_resource_buckets_with_pcie(
        geometry, chip, parallel, pure, zero_w
    )[0]
    assert hbm_zero_w > 0.0
    assert hbm_zero_w == pytest.approx(
        unpadded_strict_resource_buckets_with_pcie(
            encoder, chip, parallel, replace(pure, execution="full"), zero_w
        )[0]
    )
    # Short chunks (<= sliding_window) skip the decoder too; final CED would not.
    short = replace(pure, prefill_tokens=_CED_SHORT_PREFILL)
    assert "lm_head" not in {m.name for m in costs(geometry, short)}
    assert "lm_head" in {
        m.name for m in costs(geometry, replace(short, ced_prefill_final=True))
    }

    # Mixed non-final step: decoder layers and lm_head see the decode rows only.
    mixed = rf.StepShape(
        batch=4,
        context=_KV_TEST_CONTEXT,
        prefill_tokens=_CED_MED_PREFILL,
        execution="ced",
        ced_prefill_final=False,
    )
    decode_rows_only = replace(mixed, prefill_tokens=0, execution="full")
    assert costs(geometry, mixed) == _merge_module_costs(
        (
            *costs(encoder, replace(mixed, execution="full"), "lm_head"),
            *costs(decoder, decode_rows_only, "embed"),
        )
    )
    # Default StepShape is a final chunk: decoder layers replay the prompt tail.
    final = replace(mixed, ced_prefill_final=True)
    assert rf.StepShape(batch=4, execution="ced").ced_prefill_final
    assert costs(geometry, final) == _merge_module_costs(
        (
            *costs(encoder, replace(final, execution="full"), "lm_head"),
            *costs(decoder, _ced_replay_shape(geometry, final), "embed"),
        )
    )
    assert costs(geometry, final) != costs(geometry, mixed)

    opts = rf.FloorOptions(dtypes=dtypes)

    def floor(shape: rf.StepShape) -> rf.StepFloor:
        return rf.step_floor(geometry, chip, parallel, shape, opts)

    pure_final = replace(pure, ced_prefill_final=True)
    assert floor(pure).hard_floor_s < floor(pure_final).hard_floor_s
    assert floor(pure).serial_estimate_s < floor(pure_final).serial_estimate_s
    assert floor(mixed).hard_floor_s <= floor(final).hard_floor_s
    assert floor(mixed).serial_estimate_s < floor(final).serial_estimate_s
    for shape in (pure, mixed):
        fl = floor(shape)
        assert fl.hard_floor_s <= fl.envelope_floor_s <= fl.serial_estimate_s
    # Without a prefill chunk the flag is inert.
    decode = rf.StepShape(batch=4, context=_KV_TEST_CONTEXT, execution="ced")
    assert floor(replace(decode, ced_prefill_final=False)).hard_floor_s == (
        pytest.approx(floor(decode).hard_floor_s)
    )


def test_deepseek_v41_ced_non_final_chunk_pp_handoff_and_prefill_draft() -> None:
    """Verify PP>1 CED stages, P2P handoff, and prefill drafting on non-final chunks."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = replace(rf.dtypes_from_hf_config(raw_cfg), kv=FP8_BYTES, kv_dtype="fp8")
    chip = rf.CHIPS["tpu7x"]
    pp2 = rf.Parallel(
        tp=1,
        dp=_DP_LOCAL_RANKS,
        ep=_DP_LOCAL_RANKS,
        moe="ep",
        pp=2,
        ranks_per_chip=chip.cores_per_chip,
    )
    par1 = replace(pp2, pp=1)
    encoder = stage_slice_geometry(geometry, 0, _CED_BOUNDARY)
    decoder = stage_slice_geometry(geometry, _CED_BOUNDARY, _TRUNK_LAYERS)
    pure = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=_CED_MED_PREFILL,
        execution="ced",
        ced_prefill_final=False,
    )
    mixed = rf.StepShape(
        batch=4,
        context=_KV_TEST_CONTEXT,
        prefill_tokens=_CED_MED_PREFILL,
        execution="ced",
        ced_prefill_final=False,
    )
    # Decoder stage is idle on a pure non-final chunk; zero rows cross the boundary.
    assert pass_costs(decoder, par1, pure, dtypes, chip=chip) == ()
    pure_handoff = _stage_handoff_shape(encoder, pure)
    assert pure_handoff.prefill_tokens == 0
    assert pure_handoff.batch * pure_handoff.rows_per_seq == 0
    # Mixed: only decode rows cross; the final chunk also hands off the replay tail.
    mixed_handoff = _stage_handoff_shape(encoder, mixed)
    assert (mixed_handoff.batch, mixed_handoff.prefill_tokens) == (4, 0)
    final_handoff = _stage_handoff_shape(
        encoder, replace(mixed, ced_prefill_final=True)
    )
    assert final_handoff.prefill_tokens == _SLIDING_WINDOW

    # The pass_costs PP branch and step_floor's PP path size pp_p2p the same way.
    p2p_per_row = float(geometry.hidden * geometry.hc_mult) * BF16_BYTES
    opts = rf.FloorOptions(dtypes=dtypes)
    for shape, rows in ((pure, 0), (mixed, 4)):
        for mods in (
            pass_costs(geometry, pp2, shape, dtypes, chip=chip),
            rf.step_floor(geometry, chip, pp2, shape, opts).modules,
        ):
            p2p = next(m for m in mods if m.name == "pp_p2p")
            assert p2p.collectives[0].payload == pytest.approx(rows * p2p_per_row)
    pp_sum = {
        final_flag: scale_pp_stage_floor(
            geometry,
            chip,
            pp2,
            (replace(pure, ced_prefill_final=final_flag), opts),
            (_CED_BOUNDARY, _TRUNK_LAYERS - _CED_BOUNDARY),
            reduce="sum",
        )
        for final_flag in (False, True)
    }
    assert pp_sum[False].serial_estimate_s < pp_sum[True].serial_estimate_s
    assert pp_sum[False].hard_floor_s < pp_sum[True].hard_floor_s

    # Prefill drafting reads decoder states, so a non-final chunk drafts nothing.
    parallel = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    draft_shape = replace(pure, prefill_draft=True)
    assert not rf.step.prefill_draft_modules(
        geometry, chip, parallel, draft_shape, opts
    )
    assert rf.step.prefill_draft_modules(
        geometry, chip, parallel, replace(draft_shape, ced_prefill_final=True), opts
    )
