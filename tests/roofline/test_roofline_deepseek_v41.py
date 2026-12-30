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

import math
from collections.abc import Mapping
from dataclasses import fields, replace
from typing import Literal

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
    load_locked_bundle,
    load_locked_config,
    make_scenario,
    modules_by_name,
    run_cli_json,
)
from vllm_torchtpu.roofline.collectives import eval_link_subset_bound_s
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    CSA2_INDEX_RECORD_BYTES,
    FP8_BYTES,
    FP8_UE8M0_32X32_BYTES,
    FP8_UE8M0_BYTES,
    MATMUL_FLOP_PER_MAC,
    MXFP4_BYTES,
    UNIT_GIGA,
)
from vllm_torchtpu.roofline.geometry import draft_layer_geometry
from vllm_torchtpu.roofline.hf_loader import audit_hf_config
from vllm_torchtpu.roofline.memory import kv_bytes_per_core_parts
from vllm_torchtpu.roofline.modules import (
    _pp_handoff_mods,
    _stage_handoff_shape,
    activation_wire_bytes,
    host_table_elem_bytes,
    kv_bytes_per_token_per_layer,
    pass_costs,
)
from vllm_torchtpu.roofline.partition import (
    combine_modules,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.solver import (
    _build_prefill_option,
    _decode_capacity_profile,
    _SolveContext,
)
from vllm_torchtpu.roofline.step import (
    UnpaddedFloorOptions,
    unpadded_strict_resource_buckets_with_pcie,
)

_DSV41_FIXTURE = FIXTURES_DIR / "deepseek_v4_1_flash.json"
_GIB = float(1024**3)
_TPU_CHIP = rf.CHIPS["tpu7x"]
_HOST_RESIDENCY_MODES: tuple[Literal["host", "first", "hbm"], ...] = (
    "host",
    "first",
    "hbm",
)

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
_CANDIDATE_SCAN_CAP = 2048 * 8
_CED_BOUNDARY = 20
_CSA2_ALIGNED_LATENT_BYTES = 640.0
_CSA2_SWA_BYTES_PER_TOK = float(_HEAD_DIM) * BF16_BYTES
_QK_ROPE_HEAD_DIM = 64
_CSA2_BF16_LATENT_BYTES = float(_HEAD_DIM) * BF16_BYTES
_CSA2_FP8_RAW_BYTES = (
    float(_HEAD_DIM - _QK_ROPE_HEAD_DIM) * FP8_BYTES
    + float(_QK_ROPE_HEAD_DIM) * BF16_BYTES
)
_CSA2_SCORE_CONTEXT = 200
_CSA2_SCORE_TP = 8
_CSA2_SCORE_KV_SPLIT = 4
_SCORE_PV_MATS = 2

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
_CED_PRE_BOUNDARY_HANDOFF_TOKENS = _CED_MED_PREFILL // 2
_PP4_BOUNDARIES = ((0, 10), (10, 20), (20, 30), (30, 40))

_NON_CSA2_LOCKED_FIXTURES: list[str] = [
    fixture_name
    for fixture_name in LOCKED_FIXTURE_FILES
    if "csa2"
    not in rf.SUPPORTED_MODELS[
        rf.resolve_model_identity(load_locked_config(fixture_name)).canonical_id
    ].allowed_primitives
]


def _with_text(
    raw_cfg: dict[str, object], overrides: Mapping[str, object]
) -> dict[str, object]:
    """Return a copy of raw_cfg with overrides merged into text_config."""
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    return {**raw_cfg, "text_config": {**dict(raw_text), **overrides}}


def _hbm_weights(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    parallel: rf.Parallel,
    residency: Literal["auto", "first", "hbm", "host"],
    seq_ctx: tuple[int, int] = (0, 0),
) -> float:
    """Return per-core HBM weight bytes under a host-table residency mode."""
    return rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        parallel,
        rf.SeqKvLayout(seq_ctx[0], seq_ctx[1], host_table_residency=residency),
        chip=_TPU_CHIP,
    ).weights


def _prefill_floor(
    geometry: rf.ModelGeometry,
    parallel: rf.Parallel,
    opts: rf.FloorOptions,
    tokens: int,
    execution: Literal["ced", "full"] = "full",
) -> rf.StepFloor:
    """Evaluate a pure-prefill step floor for DeepSeek-V4.1."""
    return rf.step_floor(
        geometry,
        _TPU_CHIP,
        parallel,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=tokens, execution=execution
        ),
        opts,
    )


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
    assert dtypes.w_dense_dtype == "fp8_block"
    assert dtypes.w_expert == pytest.approx(MXFP4_BYTES)
    assert dtypes.w_aux == pytest.approx(BF16_BYTES)
    assert dtypes.router == pytest.approx(BF16_BYTES)
    assert dtypes.kv == pytest.approx(FP8_BYTES)
    assert dtypes.lm_head == pytest.approx(BF16_BYTES)
    assert dtypes.act == "a8"

    sparse = geometry.sparse_attn
    assert sparse is not None
    assert sparse.kind == "csa2"
    assert sparse.kv_source_layer_ids == _KV_SOURCE_LAYERS
    assert sparse.index_source_layer_ids == _INDEX_SOURCE_LAYERS
    assert sparse.candidate_scan_cap == _CANDIDATE_SCAN_CAP
    assert sparse.index_record_bytes == pytest.approx(CSA2_INDEX_RECORD_BYTES)
    assert sparse.ced_boundary == _CED_BOUNDARY
    assert sparse.swa_bytes_per_tok == pytest.approx(_CSA2_SWA_BYTES_PER_TOK)
    assert sparse.o_lora_rank == _O_LORA_RANK
    assert sparse.o_groups == _O_GROUPS

    assert len(geometry.host_tables) == len(_ENGRAM_LAYER_IDS)
    for spec, layer_id, rows in zip(
        geometry.host_tables,
        _ENGRAM_LAYER_IDS,
        (_ENGRAM_ROWS_L1, _ENGRAM_ROWS_L14),
        strict=True,
    ):
        assert spec.layer_ids == (layer_id,)
        assert spec.elem_count == rows * _ENGRAM_HEAD_DIM
        assert spec.shard_axis == "dp_local"
        assert spec.default_hbm_resident is False
        assert spec.h2d_bytes_per_tok == pytest.approx(_ENGRAM_H2D_PER_LAYER_BYTES)
        assert spec.dense_proj_params == _ENGRAM_DENSE_PROJ_PER_LAYER
    assert sum(s.h2d_bytes_per_tok for s in geometry.host_tables) == pytest.approx(
        _ENGRAM_TOTAL_H2D_BYTES
    )

    draft = geometry.draft
    assert draft is not None
    assert draft.kind == "dspark"
    assert draft.num_layers == _DRAFT_LAYERS
    assert draft.layer_kind == "csa2"
    assert draft.num_experts == _DRAFT_EXPERTS
    assert draft.top_k == _DRAFT_TOP_K
    assert draft.block_size == _DRAFT_BLOCK_SIZE
    assert draft.fc_in_mult == _DRAFT_FC_IN_MULT
    assert draft.fc_replicated is False
    assert draft.markov_rank == _DRAFT_MARKOV_RANK


def _assert_dsv41_param_and_engram_conservation(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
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
    assert params.router == pytest.approx(
        float(_TRUNK_LAYERS * _ROUTED_EXPERTS * _HIDDEN_SIZE)
    )
    assert params.hc == pytest.approx(
        float(_TRUNK_LAYERS * (_HC_MULT**2) * _HIDDEN_SIZE)
    )

    trunk_with_engram_proj = params.total_params - params.mtp - expected_engram_elems
    trunk_plus_engram = params.total_params - params.mtp
    inactive_trunk = float(_TRUNK_LAYERS * (_ROUTED_EXPERTS - _TOP_K)) * exp_mat
    assert params.active_params_per_token == pytest.approx(
        params.total_params
        - expected_engram_elems
        - inactive_trunk
        - float(_DRAFT_LAYERS * (_DRAFT_EXPERTS - _DRAFT_TOP_K)) * exp_mat
    )
    trunk_active_excl_embed = trunk_with_engram_proj - inactive_trunk - expected_embed
    assert trunk_with_engram_proj / 1e9 == pytest.approx(551.83, abs=0.1)
    assert trunk_plus_engram / 1e9 == pytest.approx(748.44, abs=0.1)
    assert params.total_params / 1e9 == pytest.approx(762.67, abs=0.1)
    assert trunk_active_excl_embed / 1e9 == pytest.approx(16.08, abs=0.1)

    for residency in ("auto", "hbm", "host", "first"):
        mode: Literal["auto", "hbm", "host", "first"] = residency
        offloaded = sum(
            float(spec.elem_count)
            * (
                1.0
                - rf.host_table_hbm_fraction(
                    spec, idx, mode, num_layers=geometry.num_layers
                )
            )
            for idx, spec in enumerate(geometry.host_tables)
        )
        unit_w = _hbm_weights(geometry, UNIT_DTYPES, UNIT_PARALLEL, mode)
        assert abs((params.total_params - offloaded) - unit_w) <= UNIT_BYTE_TOL

    w_all = _hbm_weights(geometry, dtypes, UNIT_PARALLEL, "hbm")
    w_host = _hbm_weights(geometry, dtypes, UNIT_PARALLEL, "host")
    assert (w_all - w_host) / _GIB == pytest.approx(
        _ENGRAM_HOST_GIB_EXPECTED, abs=_HOST_GIB_TOL
    )

    parallel_dp8 = rf.Parallel(tp=1, dp=_DP_LOCAL_RANKS, ep=_DP_LOCAL_RANKS, moe="ep")
    w_first_dp8 = _hbm_weights(geometry, dtypes, parallel_dp8, "first")
    w_host_dp8 = _hbm_weights(geometry, dtypes, parallel_dp8, "host")
    assert (w_first_dp8 - w_host_dp8) / _GIB == pytest.approx(
        _ENGRAM_FIRST_RANK_GIB_EXPECTED, abs=_HOST_GIB_TOL
    )


def _assert_dsv41_kv_and_ced_soundness(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
) -> None:
    """Verify CSA2 KV bytes (640B latent + 132B idx + 1024B SWA) and CED soundness."""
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
    expected_lin = (
        float(len(_KV_SOURCE_LAYERS)) * _CSA2_ALIGNED_LATENT_BYTES
        + float(len(_INDEX_SOURCE_LAYERS)) * CSA2_INDEX_RECORD_BYTES
    )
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

    mla_step = modules_by_name(
        geometry,
        parallel_dp8,
        rf.StepShape(batch=_KV_READ_BATCH, context=_KV_READ_CONTEXT),
        fp8_kv_dtypes,
        chip=chip,
    )["mla"]
    mla_zero = modules_by_name(
        geometry,
        parallel_dp8,
        rf.StepShape(batch=0, rows_per_seq=0, context=0),
        fp8_kv_dtypes,
        chip=chip,
    )["mla"]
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
        * CSA2_INDEX_RECORD_BYTES
        + float(_TRUNK_LAYERS * _KV_READ_BATCH * min(_KV_READ_CONTEXT, _SLIDING_WINDOW))
        * _CSA2_SWA_BYTES_PER_TOK
    )
    assert (mla_step.hbm_bytes - mla_zero.hbm_bytes) == pytest.approx(
        expected_decode_kv_read
    )

    floor_options = rf.FloorOptions(dtypes=fp8_kv_dtypes)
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

    short_full = _prefill_floor(
        geometry, parallel_dp8, floor_options, _CED_SHORT_PREFILL, "full"
    )
    short_ced = _prefill_floor(
        geometry, parallel_dp8, floor_options, _CED_SHORT_PREFILL, "ced"
    )
    assert short_ced.hard_floor_s == pytest.approx(short_full.hard_floor_s)

    med_ced = _prefill_floor(
        geometry, parallel_dp8, floor_options, _CED_MED_PREFILL, "ced"
    )
    long_full = _prefill_floor(
        geometry, parallel_dp8, floor_options, _CED_LONG_PREFILL, "full"
    )
    long_ced = _prefill_floor(
        geometry, parallel_dp8, floor_options, _CED_LONG_PREFILL, "ced"
    )
    assert 0.0 < med_ced.hard_floor_s < long_ced.hard_floor_s < long_full.hard_floor_s
    assert long_ced.serial_estimate_s < long_full.serial_estimate_s

    post_stage = stage_slice_geometry(geometry, _CED_BOUNDARY, _TRUNK_LAYERS)
    assert post_stage.sparse_attn is not None
    assert post_stage.sparse_attn.ced_post_only is True
    post_med = _prefill_floor(
        post_stage, parallel_dp8, floor_options, _CED_MED_PREFILL, "ced"
    )
    post_long = _prefill_floor(
        post_stage, parallel_dp8, floor_options, _CED_LONG_PREFILL, "ced"
    )
    assert post_med.hard_floor_s == pytest.approx(post_long.hard_floor_s)
    _assert_dsv41_ced_window_boundary(geometry, post_stage, parallel_dp8, floor_options)


def _assert_dsv41_ced_window_boundary(
    geometry: rf.ModelGeometry,
    post_stage: rf.ModelGeometry,
    parallel: rf.Parallel,
    floor_options: rf.FloorOptions,
) -> None:
    """Verify exact CED sliding-window boundary (128 vs 129) and post-stage parity."""
    at_sw_full = _prefill_floor(geometry, parallel, floor_options, _SLIDING_WINDOW)
    at_sw_ced = _prefill_floor(
        geometry, parallel, floor_options, _SLIDING_WINDOW, "ced"
    )
    assert at_sw_ced.hard_floor_s == pytest.approx(at_sw_full.hard_floor_s)
    assert at_sw_ced.serial_estimate_s == pytest.approx(at_sw_full.serial_estimate_s)

    over_sw_full = _prefill_floor(
        geometry, parallel, floor_options, _SLIDING_WINDOW + 1
    )
    over_sw_ced = _prefill_floor(
        geometry, parallel, floor_options, _SLIDING_WINDOW + 1, "ced"
    )
    assert over_sw_ced.hard_floor_s < over_sw_full.hard_floor_s
    assert over_sw_ced.serial_estimate_s < over_sw_full.serial_estimate_s

    post_sw_full = _prefill_floor(post_stage, parallel, floor_options, _SLIDING_WINDOW)
    post_med_ced = _prefill_floor(
        post_stage, parallel, floor_options, _CED_MED_PREFILL, "ced"
    )
    assert post_med_ced.hard_floor_s == pytest.approx(post_sw_full.hard_floor_s)
    assert post_med_ced.serial_estimate_s == pytest.approx(
        post_sw_full.serial_estimate_s
    )


def _assert_dsv41_draft_fc_sharding(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
) -> None:
    """Verify inline DSpark draft_fc shards across TP and emits draft_fc_ag."""
    parallel = rf.Parallel(
        tp=_CSA2_SCORE_TP,
        ep=_CSA2_SCORE_TP,
        moe="ep",
        ranks_per_chip=chip.cores_per_chip,
    )
    spec_floor = rf.spec_cycle_floor(
        geometry,
        chip,
        parallel,
        rf.SpecShape(
            batch=_KV_READ_BATCH, context=_KV_TEST_CONTEXT, spec_k=_DRAFT_BLOCK_SIZE
        ),
        rf.FloorOptions(dtypes=dtypes),
    )
    draft_fc = next(mod for mod in spec_floor.modules if mod.name == "draft_fc")
    fc_elems = float(_DRAFT_FC_IN_MULT * _HIDDEN_SIZE * _HIDDEN_SIZE // _CSA2_SCORE_TP)
    assert draft_fc.hbm_bytes == pytest.approx(fc_elems * BF16_BYTES)
    assert draft_fc.bf16_flops == pytest.approx(
        MATMUL_FLOP_PER_MAC * float(_KV_READ_BATCH) * fc_elems
    )
    fc_ags = [coll for coll in draft_fc.collectives if coll.name == "draft_fc_ag"]
    assert len(fc_ags) == 1
    assert fc_ags[0].group == _CSA2_SCORE_TP
    assert fc_ags[0].payload == pytest.approx(
        float(_KV_READ_BATCH * _HIDDEN_SIZE) * activation_wire_bytes(dtypes.act)
    )


def test_deepseek_v41_flash_oracle_and_ced_soundness() -> None:
    """Verify DeepSeek-V4.1 oracle params, Engram, KV, CED, and index_head_dim."""
    raw_cfg = load_locked_config("deepseek_v4_1_flash.json")
    geometry = rf.from_hf_config(raw_cfg, model_ref="deepseek-ai/DeepSeek-V4.1-Flash")
    dtypes = rf.dtypes_from_hf_config(raw_cfg)
    chip = rf.CHIPS["tpu7x"]

    _assert_dsv41_specs(geometry, dtypes)
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    raw_ratios = raw_text["compress_ratios"]
    assert isinstance(raw_ratios, list)
    assert geometry.compress_ratios == tuple(
        float(val) for val in raw_ratios[:_TRUNK_LAYERS]
    )
    _assert_dsv41_param_and_engram_conservation(geometry, dtypes)
    _assert_dsv41_kv_and_ced_soundness(geometry, dtypes, chip)
    _assert_dsv41_draft_fc_sharding(geometry, dtypes, chip)

    alt_cfg = _with_text(raw_cfg, {"index_head_dim": _ALT_INDEX_HEAD_DIM})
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

    floor_options = rf.FloorOptions(dtypes=dtypes)
    floor_host, floor_first = (
        rf.spec_cycle_floor(
            geometry,
            chip,
            parallel,
            rf.SpecShape(
                batch=4,
                context=_KV_TEST_CONTEXT,
                spec_k=_DRAFT_BLOCK_SIZE,
                execution="ced",
                host_table_residency=residency,
            ),
            floor_options,
        )
        for residency in ("host", "first")
    )
    _assert_dsv41_spec_pcie_and_markov(floor_host, floor_first, chip)
    assert floor_host.hard_floor_s <= floor_first.hard_floor_s
    for floor_val in (floor_host, floor_first):
        assert (
            floor_val.hard_floor_s
            <= floor_val.envelope_floor_s
            <= floor_val.serial_estimate_s
        )


def _assert_dsv41_spec_pcie_and_markov(
    floor_host: rf.StepFloor,
    floor_first: rf.StepFloor,
    chip: rf.ChipSpec,
) -> None:
    """Verify exact Engram PCIe H2D timing (with ranks_per_chip) and draft_markov."""
    verify_rows = _KV_READ_BATCH * (_DRAFT_BLOCK_SIZE + 1)
    expected_pcie_first = (
        float(verify_rows * chip.cores_per_chip)
        * _ENGRAM_H2D_PER_LAYER_BYTES
        / chip.pcie_bw
    )
    assert floor_first.pcie_s == pytest.approx(expected_pcie_first)
    assert floor_host.pcie_s == pytest.approx(2.0 * floor_first.pcie_s)

    markov_mod = next(mod for mod in floor_host.modules if mod.name == "draft_markov")
    markov_elems = float(2 * _VOCAB_SIZE * _DRAFT_MARKOV_RANK)
    assert markov_mod.hbm_bytes == pytest.approx(markov_elems * BF16_BYTES)
    assert markov_mod.bf16_flops == pytest.approx(
        MATMUL_FLOP_PER_MAC * float(_KV_READ_BATCH * _DRAFT_BLOCK_SIZE) * markov_elems
    )


@pytest.mark.parametrize("fixture_name", _NON_CSA2_LOCKED_FIXTURES)
@pytest.mark.parametrize(
    ("key", "value", "match_pattern"),
    [
        ("index_source_layer_ids", [0], "CSA2"),
        ("o_lora_rank", _ALT_O_LORA_RANK, "o_lora_rank"),
    ],
)
def test_non_csa2_models_reject_csa2_sparse_attention_keys(
    fixture_name: str,
    key: str,
    value: object,
    match_pattern: str,
) -> None:
    """Verify non-CSA2 locked models fail closed on each CSA2 key individually."""
    cfg = load_locked_config(fixture_name)
    text_target = cfg.get("text_config")
    target = text_target if isinstance(text_target, dict) else cfg
    target[key] = value

    with pytest.raises(rf.UnsupportedArchitectureError, match=match_pattern):
        rf.supports(cfg)
    with pytest.raises(rf.UnsupportedArchitectureError, match=match_pattern):
        rf.from_hf_config(cfg)
    audit = audit_hf_config(cfg)
    assert audit.onboarding_tier == "tier2_primitive_needed"
    assert audit.geometry is None
    assert any(match_pattern in reason for reason in audit.blocking_reasons)


@pytest.mark.parametrize(
    ("layer_type", "expected_kind", "extra_overrides"),
    [
        ("dsa", "dsa", {}),
        ("full_attention", "gqa", {}),
        ("linear_attention", "gdn", {"linear_conv_kernel_dim": 4}),
    ],
)
def test_deepseek_v41_rejects_disallowed_layer_kinds(
    layer_type: str,
    expected_kind: str,
    extra_overrides: Mapping[str, object],
) -> None:
    """Verify DeepSeek-V4.1 rejects layer families outside {csa2, mla}."""
    bad_cfg = _with_text(
        load_locked_config("deepseek_v4_1_flash.json"),
        {"layer_types": [layer_type] * _TRUNK_LAYERS, **extra_overrides},
    )
    with pytest.raises(rf.UnsupportedArchitectureError, match=expected_kind):
        rf.supports(bad_cfg)
    with pytest.raises(rf.UnsupportedArchitectureError, match=expected_kind):
        rf.from_hf_config(bad_cfg)


@pytest.mark.parametrize(
    ("overrides", "match_pattern"),
    [
        ({"kv_source_layer_ids": [40]}, "kv_source_layer_ids"),
        ({"index_source_layer_ids": [-1]}, "index_source_layer_ids"),
        ({"engram_layer_ids": [40]}, "engram_layer_ids"),
        ({"candidate_source_layer_id": 40}, "candidate_source_layer_id"),
        ({"engram_num_embeddings": [1000]}, "engram_num_embeddings"),
        ({"engram_head_dim": 0}, "engram_head_dim"),
        ({"engram_n_heads": 0}, "engram_n_heads"),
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
def test_deepseek_v41_fail_closed_validation(
    overrides: dict[str, object],
    match_pattern: str,
) -> None:
    """Verify DeepSeek-V4.1 rejects invalid CSA2, Engram, DSpark, and index fields."""
    bad_cfg = _with_text(load_locked_config("deepseek_v4_1_flash.json"), overrides)
    with pytest.raises(ValueError, match=match_pattern):
        rf.from_hf_config(bad_cfg)
    if "index_topk" in overrides:
        with pytest.raises(ValueError, match=match_pattern):
            rf.supports(bad_cfg)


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
    w_host, w_first, w_hbm = (
        _hbm_weights(geometry, dtypes, parallel, mode, (1, 1024))
        for mode in _HOST_RESIDENCY_MODES
    )
    expected_engram_hbm = sum(
        float(t.elem_count) * host_table_elem_bytes(t, dtypes) / float(parallel.tp)
        for t in engram_tables
    )
    assert (w_hbm - w_host) == pytest.approx(expected_engram_hbm)
    assert w_host < w_first < w_hbm

    multi_host = rf.Parallel(
        tp=8, dp=2, ep=16, moe="ep", ranks_per_chip=chip.cores_per_chip
    )
    assert chip.chips_per_host * chip.cores_per_chip == parallel.tp
    assert (
        _hbm_weights(geometry, dtypes, multi_host, "hbm", (1, 1024))
        - _hbm_weights(geometry, dtypes, multi_host, "host", (1, 1024))
    ) == pytest.approx(expected_engram_hbm)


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
        "--no-crossover",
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
    draft_mla = modules_by_name(draft_geom, parallel, prefill_shape, dtypes, chip=chip)[
        "mla"
    ]
    sw_equiv_mla = modules_by_name(
        replace(draft_geom, index_topk=_SLIDING_WINDOW),
        parallel,
        prefill_shape,
        dtypes,
        chip=chip,
    )["mla"]
    non_swa_mla = modules_by_name(
        replace(
            draft_geom,
            sparse_attn=replace(draft_geom.sparse_attn, swa_only_csa2=False),
        ),
        parallel,
        prefill_shape,
        dtypes,
        chip=chip,
    )["mla"]
    assert draft_mla.bf16_flops == pytest.approx(sw_equiv_mla.bf16_flops)
    assert non_swa_mla.bf16_flops > 3.0 * draft_mla.bf16_flops


def test_deepseek_v41_pp10_ced_stage_cache_parity() -> None:
    """Verify DeepSeek-V4.1 PP=10 CED stage cache preserves boundary handoff."""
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
                include_embed=is_first,
                include_lm_head=is_last,
            )
            if (mod.name != "embed" or is_first) and (mod.name != "lm_head" or is_last)
        ]
        if is_last:
            mods.extend(
                rf.step.prefill_draft_modules(geometry, chip, parallel, ced_shape, opts)
            )
        else:
            handoff_shape = rf.StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=(
                    _SLIDING_WINDOW
                    if pos + count >= _CED_BOUNDARY
                    else _CED_PRE_BOUNDARY_HANDOFF_TOKENS
                ),
            )
            assert _stage_handoff_shape(stage_geom, ced_shape).prefill_tokens * (
                1.0 - _stage_handoff_shape(stage_geom, ced_shape).prefix_hit_rate
            ) == pytest.approx(float(handoff_shape.prefill_tokens))
            mods.extend(_pp_handoff_mods(stage_geom, chip, parallel, handoff_shape))
        sf = combine_modules(
            tuple(mods), chip, opts.collective_latency_s, parallel=parallel
        )
        direct_ici += sf.ici_s
        direct_serial += sf.serial_estimate_s
        pos += count

    assert cached_sum.ici_s == pytest.approx(direct_ici, rel=1e-9)
    assert cached_sum.serial_estimate_s == pytest.approx(direct_serial, rel=1e-9)


def test_deepseek_v41_pinned_pp_part_matches_default_host_table_and_offload() -> None:
    """Verify DeepSeek-V4.1 pinned pp_part matches default host-table/offload HBM."""
    bundle = load_locked_bundle("deepseek_v4_1_flash.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    par = rf.Parallel(tp=2, pp=4, ranks_per_chip=2, mesh_axes=(2, 2, 1, 1))
    pinned_part = (10, 10, 10, 10)
    hbm_b = float(chip.hbm_bytes)
    min_hbm_gb = 88.0

    for off_gb, residency in ((0.0, "first"), (64.0, "hbm")):
        sc = replace(
            make_scenario("dsv41", isl=8192, osl=256, kv_offload_gb=off_gb),
            host_table_residency=residency,
        )
        ctx = _SolveContext(
            geometry=bundle.geometry,
            dtypes=bundle.dtypes,
            chip=chip,
            scenario=sc,
            mode="disagg",
            max_chips=4,
            max_instances=None,
            hbm_reserve_gb=0.0,
            hbm_limit_b=hbm_b,
            hbm_limit_gb=hbm_b / UNIT_GIGA,
            effective_accept_len=1.0,
            spec_k=0,
            ctx_full=sc.isl + sc.osl,
            ctx_mid=sc.isl + sc.osl // 2,
            eff_isl=math.ceil(sc.isl * (1.0 - sc.prefix_hit_rate)),
            n_chunks=1,
            c_max=32,
            shared_prefix_tokens=round(sc.isl * sc.prefix_hit_rate),
            collective_latency_s=0.0,
            sort_by="throughput",
        )
        pref_def = _build_prefill_option(ctx, topo, par)
        pref_pin = _build_prefill_option(ctx, topo, par, pp_part=pinned_part)
        assert pref_def is not None
        assert pref_pin is not None
        assert pref_pin.hbm_bd.total == pref_def.hbm_bd.total
        assert pref_pin.ttft_ms == pref_def.ttft_ms
        assert pref_pin.hbm_bd.total / UNIT_GIGA > min_hbm_gb

        dec_def = _decode_capacity_profile(ctx, par)
        dec_pin = _decode_capacity_profile(ctx, par, pp_part=pinned_part)
        for fld in fields(dec_def):
            assert getattr(dec_pin, fld.name) == getattr(dec_def, fld.name)
        assert dec_pin.w_base_b / UNIT_GIGA > min_hbm_gb


def test_deepseek_v41_unpadded_ced_pp_host_tables_never_exceeds_full() -> None:
    """Verify DeepSeek-V4.1 unpadded CED never exceeds full across PP and hit rates."""
    bundle = load_locked_bundle("deepseek_v4_1_flash.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    tol = 1.0 + 1e-9

    for pp in (2, 4, 8):
        par = rf.Parallel(tp=max(1, 8 // pp), pp=pp, ranks_per_chip=2)
        for zero_weights in (False, True):
            opts = UnpaddedFloorOptions(
                dtypes=bundle.dtypes, topology=topo, zero_weights=zero_weights
            )
            for hit, prefill_tokens in (
                (0.0, 4096),
                (0.5, 4096),
                (0.9999, 65536),
                (1.0, 65536),
            ):
                sh_full = rf.StepShape(
                    batch=0,
                    rows_per_seq=0,
                    context=0,
                    prefill_tokens=prefill_tokens,
                    prefix_hit_rate=hit,
                    execution="full",
                )
                fh, fm, fv, fload, fp = unpadded_strict_resource_buckets_with_pcie(
                    bundle.geometry, chip, par, sh_full, opts
                )
                ch, cm, cv, cload, cp = unpadded_strict_resource_buckets_with_pcie(
                    bundle.geometry, chip, par, replace(sh_full, execution="ced"), opts
                )
                assert ch <= fh * tol + 1e-15
                assert cm <= fm * tol + 1e-15
                assert cv <= fv * tol + 1e-15
                assert cp <= fp * tol + 1e-15
                assert (
                    eval_link_subset_bound_s(cload, chip, topo)
                    <= eval_link_subset_bound_s(fload, chip, topo) * tol + 1e-15
                )


def test_deepseek_v41_csa2_bf16_kv_and_score_flops_no_double_rope(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CSA2 BF16 KV, score+PV FLOPs, and dcp_q_ag do not double-count RoPE."""
    bundle = load_locked_bundle("deepseek_v4_1_flash.json")
    geometry = bundle.geometry
    chip = rf.CHIPS["tpu7x"]
    bf16_kv = replace(bundle.dtypes, kv=BF16_BYTES, kv_dtype="bf16")
    fp8_kv = replace(bundle.dtypes, kv=FP8_BYTES, kv_dtype="fp8")
    par_dcp = rf.Parallel(
        tp=_CSA2_SCORE_TP, kv_split=_CSA2_SCORE_KV_SPLIT, ep=_CSA2_SCORE_TP
    )

    for dt, physical, expected_b in (
        (bf16_kv, True, _CSA2_BF16_LATENT_BYTES),
        (bf16_kv, False, _CSA2_BF16_LATENT_BYTES),
        (fp8_kv, True, _CSA2_ALIGNED_LATENT_BYTES),
        (fp8_kv, False, _CSA2_FP8_RAW_BYTES),
    ):
        assert kv_bytes_per_token_per_layer(
            geometry, dt, par_dcp, "mla", physical=physical
        ) == pytest.approx(expected_b)

    kv_lin, _ = kv_bytes_per_core_parts(
        geometry,
        bf16_kv,
        par_dcp,
        _KV_TEST_CONTEXT,
        physical=True,
        include_mtp_kv=False,
        chip=chip,
    )
    expected_lin = (
        float(len(_KV_SOURCE_LAYERS)) * _CSA2_BF16_LATENT_BYTES
        + float(len(_INDEX_SOURCE_LAYERS)) * CSA2_INDEX_RECORD_BYTES
    ) / float(par_dcp.kv_split)
    assert kv_lin == pytest.approx(expected_lin)

    mla_base = modules_by_name(
        geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_CSA2_SCORE_CONTEXT),
        bf16_kv,
        chip=chip,
    )["mla"]
    mla_next = modules_by_name(
        geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_CSA2_SCORE_CONTEXT + 1),
        bf16_kv,
        chip=chip,
    )["mla"]
    local_q_heads = _NUM_HEADS // par_dcp.tp
    expected_delta_flops = float(
        _TRUNK_LAYERS * local_q_heads * _SCORE_PV_MATS * (_HEAD_DIM + _HEAD_DIM)
    )
    assert (mla_next.strict_bf16_flops - mla_base.strict_bf16_flops) == pytest.approx(
        expected_delta_flops
    )
    assert (mla_next.bf16_flops - mla_base.bf16_flops) == pytest.approx(
        expected_delta_flops
    )

    dcp_q_ags = [c for c in mla_base.collectives if c.name == "dcp_q_ag"]
    dcp_out_rss = [c for c in mla_base.collectives if c.name == "dcp_out_rs"]
    expected_q_ag_bytes = (
        float(par_dcp.kv_split * local_q_heads * _HEAD_DIM) * BF16_BYTES
    )
    assert len(dcp_q_ags) == _TRUNK_LAYERS
    assert all(c.payload == pytest.approx(expected_q_ag_bytes) for c in dcp_q_ags)
    assert [c.payload for c in dcp_q_ags] == [c.payload for c in dcp_out_rss]

    explain_args = [
        "explain",
        "--config",
        str(_DSV41_FIXTURE),
        "--kv-dtype",
        "bf16",
        "--tp",
        str(_CSA2_SCORE_TP),
        "--kv-split",
        str(_CSA2_SCORE_KV_SPLIT),
        "--batch",
        "1",
    ]
    cli_base = run_cli_json(
        capsys, [*explain_args, "--context", str(_CSA2_SCORE_CONTEXT)]
    )
    cli_next = run_cli_json(
        capsys, [*explain_args, "--context", str(_CSA2_SCORE_CONTEXT + 1)]
    )
    assert isinstance(cli_base, list)
    assert isinstance(cli_next, list)
    cli_mla_base = next(m for m in cli_base if m["name"] == "mla")
    cli_mla_next = next(m for m in cli_next if m["name"] == "mla")
    cli_delta_hbm = (
        len(_KV_SOURCE_LAYERS) * _CSA2_BF16_LATENT_BYTES / float(par_dcp.kv_split)
    )
    assert (cli_mla_next["hbm_bytes"] - cli_mla_base["hbm_bytes"]) == pytest.approx(
        cli_delta_hbm
    )
    assert (
        cli_mla_next["hbm_bytes_min"] - cli_mla_base["hbm_bytes_min"]
    ) == pytest.approx(cli_delta_hbm)
    assert (
        cli_mla_next["bf16_flops_min"] - cli_mla_base["bf16_flops_min"]
    ) == pytest.approx(expected_delta_flops)


def test_deepseek_v41_indexer_score_and_dcp_prefix_collectives() -> None:
    """Verify DSA indexer score FLOP deltas, scan-cap saturation, and DCP prefix AG."""
    bundle = load_locked_bundle("deepseek_v4_1_flash.json")
    chip = rf.CHIPS["tpu7x"]
    fp8_kv = replace(bundle.dtypes, kv=FP8_BYTES, kv_dtype="fp8")
    par_dcp = rf.Parallel(
        tp=_CSA2_SCORE_TP, kv_split=_CSA2_SCORE_KV_SPLIT, ep=_CSA2_SCORE_TP
    )
    mla_at_topk = modules_by_name(
        bundle.geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_INDEX_TOPK),
        fp8_kv,
        chip=chip,
    )["mla"]
    mla_past_topk = modules_by_name(
        bundle.geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_INDEX_TOPK + 1),
        fp8_kv,
        chip=chip,
    )["mla"]
    expected_est = (
        float(_INDEX_TOPK + 1)
        / float(_CSA2_SCORE_KV_SPLIT)
        * MATMUL_FLOP_PER_MAC
        * float(_INDEX_HEADS * _INDEX_HEAD_DIM * len(_INDEX_SOURCE_LAYERS))
    )
    assert (mla_past_topk.fp8_flops - mla_at_topk.fp8_flops) == pytest.approx(
        expected_est
    )
    assert (
        mla_past_topk.strict_fp8_flops - mla_at_topk.strict_fp8_flops
    ) == pytest.approx(
        expected_est * float(_CSA2_SCORE_KV_SPLIT) / float(_CSA2_SCORE_TP)
    )

    mla_at_cap = modules_by_name(
        bundle.geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_CANDIDATE_SCAN_CAP),
        fp8_kv,
        chip=chip,
    )["mla"]
    mla_past_cap = modules_by_name(
        bundle.geometry,
        par_dcp,
        rf.StepShape(batch=1, rows_per_seq=1, context=_CANDIDATE_SCAN_CAP + 1),
        fp8_kv,
        chip=chip,
    )["mla"]
    assert mla_past_cap.fp8_flops == pytest.approx(mla_at_cap.fp8_flops)
    assert mla_past_cap.strict_fp8_flops == pytest.approx(mla_at_cap.strict_fp8_flops)

    mla_prefill = modules_by_name(
        bundle.geometry,
        par_dcp,
        rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=_CED_MED_PREFILL,
            prefix_hit_rate=0.5,
        ),
        fp8_kv,
        chip=chip,
    )["mla"]
    dcp_ags = [
        coll.payload
        for coll in mla_prefill.collectives
        if coll.name == "dcp_kv_ag" and coll.group == _CSA2_SCORE_KV_SPLIT
    ]
    latent_payload = float(_CED_PRE_BOUNDARY_HANDOFF_TOKENS) * _CSA2_FP8_RAW_BYTES
    index_payload = float(_CED_PRE_BOUNDARY_HANDOFF_TOKENS) * CSA2_INDEX_RECORD_BYTES
    assert sum(p == pytest.approx(latent_payload) for p in dcp_ags) == len(
        _KV_SOURCE_LAYERS
    )
    assert sum(p == pytest.approx(index_payload) for p in dcp_ags) == len(
        _INDEX_SOURCE_LAYERS
    )
