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
"""Pure-physics oracle and invariance tests for Qwen3.8-Flash-Next."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    FIXTURES_DIR,
    SWIGLU_MATS,
    UNIT_BYTE_TOL,
    UNIT_DTYPES,
    UNIT_PARALLEL,
    assert_pp_stage_weight_conservation,
    load_locked_config,
    override_locked_config,
    run_cli_json,
)
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    FP8_BLOCK_SCALE_BYTES,
    FP8_BYTES,
    FP32_BYTES,
    NVFP4_BYTES,
    UNIT_GIBI,
)
from vllm_torchtpu.roofline.hf_loader import _extract_ignored_modules, _mtp_ignore_scope
from vllm_torchtpu.roofline.memory import ffn_dense_weight_bytes, resolve_mtp_dtypes
from vllm_torchtpu.roofline.modules import (
    host_table_elem_bytes,
    host_table_h2d_bytes_per_tok,
    kv_bytes_per_token_per_layer,
    sparse_gqa_index_layer_weight_elems,
)
from vllm_torchtpu.roofline.partition import scale_pp_stage_floor, stage_slice_geometry

_FIXTURE_NAME = "qwen3_8_flash_next_fp8.json"
_HF_REPO = "Qwen/Qwen3.8-Flash-Next-FP8"

# Model dimensions from the authentic Qwen3.8-Flash-Next-FP8 HuggingFace config.
_NUM_LAYERS = 48
_FULL_ATTN_LAYERS = 12
_LINEAR_ATTN_LAYERS = 36
_PLE_LAYERS = 1
_MTP_LAYERS = 1
_HIDDEN_SIZE = 2560
_VOCAB_SIZE = 248320
_NUM_HEADS = 24
_NUM_KV_HEADS = 2
_HEAD_DIM = 256
_INDEXER_HEADS = 4
_INDEXER_HEAD_DIM = 128
_INDEXER_COMPRESS_RATIO = 4
_GDN_K_HEADS = 16
_GDN_V_HEADS = 48
_GDN_HEAD_DIM = 128
_GDN_CONV_KERNEL = 4
_NUM_EXPERTS = 512
_TOP_K = 10
_MOE_INTER = 640
_SHARED_INTER = 640
_HC_COUNT = 4
_HC_LOWRANK = 320
_PLE_EMBED_DIM = 2560
_PLE_CONV_KERNEL = 4
_NGRAM_SIZE = 3
_PLE_SPLIT_PARTS = 128
_PLE_ROWS_PER_PART = 2_500_012
_PLE_SHARD_DIM = 160
_FP8_BLOCK_SIZE = 128
_EXPECTED_W_EXPERT_BYTES = FP8_BYTES + FP8_BLOCK_SCALE_BYTES / float(
    _FP8_BLOCK_SIZE * _FP8_BLOCK_SIZE
)
_EXPECTED_PLE_TOTAL_GIB = 47.6956
_EXPECTED_PLE_CORE_GIB = 5.96195
_PLE_GIB_DIGITS = 4
_PLE_CORE_GIB_DIGITS = 5
_QSA_RING_ROWS = 8
_TP8 = 8
_PP8 = 8
_PP_CONSERVATION_CTX = 2048
_PLE_STEP_BATCH = 8
_PLE_STEP_CTX = 4096
_LONG_CTX = 32768
_PP_PREFILL_TOKS = 4096
_OVERRIDE_KV_HEADS = 4
_DOUBLED_PAGE_SCALE = 2.0
_HALF_SCALE = 0.5
_INVALID_SPLIT_NGRAM_PARTS = 0
_INVALID_PLE_EMBED_DIM = 2561
_NEGATIVE_INDEXER_BUDGET = -10
_NEGATIVE_PLE_DIM = -64
_FALLBACK_KV_LORA_RANK = 512
_PP4 = 4
_FIXED_HOST_ELEM_BYTES = 1.03125
_FIXED_HOST_H2D_BYTES = 4096.0
_FIXED_HOST_H2D_ELEMS = 4096.0
_INVALID_CONVERT_MODULES: tuple[str, ...] = ("model.layers.0.self_attn",)
_MULTI_PLE_LAYER_IDS: list[int] = [2, 16]
_PP4_UNIFORM_PARTITION: tuple[int, ...] = (12, 12, 12, 12)

_EXPECTED_QSA_LAYER_IDS: tuple[int, ...] = tuple(
    idx for idx in range(_NUM_LAYERS) if (idx + 1) % 4 == 0
)
_PP8_PARTITIONS: tuple[tuple[int, ...], ...] = (
    (4, 5, 7, 7, 7, 7, 7, 4),
    (6, 6, 6, 6, 6, 6, 7, 5),
)


def _assert_param_conservation(geometry: rf.ModelGeometry) -> None:
    """Assert closed-form parameter and unit-dtype conservation for Qwen3.8."""
    params = rf.param_counts(geometry)
    expected_routed = float(
        _NUM_LAYERS * _NUM_EXPERTS * SWIGLU_MATS * _MOE_INTER * _HIDDEN_SIZE
    )
    expected_shared = float(_NUM_LAYERS * SWIGLU_MATS * _SHARED_INTER * _HIDDEN_SIZE)
    expected_router = float(_NUM_LAYERS * _HIDDEN_SIZE * _NUM_EXPERTS)
    expected_qsa_proj = float(
        _FULL_ATTN_LAYERS
        * (
            2 * _NUM_HEADS * _HEAD_DIM
            + 2 * _NUM_KV_HEADS * _HEAD_DIM
            + _NUM_HEADS * _HEAD_DIM
        )
        * _HIDDEN_SIZE
    )
    expected_qsa_idx = float(
        _FULL_ATTN_LAYERS * (_INDEXER_HEADS + 1) * _INDEXER_HEAD_DIM * _HIDDEN_SIZE
    )
    gdn_qkv = 2 * _GDN_K_HEADS * _GDN_HEAD_DIM + _GDN_V_HEADS * _GDN_HEAD_DIM
    gdn_z = _GDN_V_HEADS * _GDN_HEAD_DIM
    expected_rec = float(
        _LINEAR_ATTN_LAYERS
        * (
            _HIDDEN_SIZE * (gdn_qkv + gdn_z)
            + gdn_z * _HIDDEN_SIZE
            + _HIDDEN_SIZE * 2 * _GDN_V_HEADS
            + gdn_qkv * _GDN_CONV_KERNEL
        )
    )
    expected_emb = float(_VOCAB_SIZE * _HIDDEN_SIZE)
    expected_hc = float(_NUM_LAYERS * 2 * _HIDDEN_SIZE * _HC_LOWRANK * _HC_COUNT)
    expected_ple_table = float(_PLE_SPLIT_PARTS * _PLE_ROWS_PER_PART * _PLE_SHARD_DIM)
    expected_ple_proj = float(
        _PLE_EMBED_DIM * (_HIDDEN_SIZE * _HC_COUNT + _HIDDEN_SIZE)
        + (_HIDDEN_SIZE * _HC_COUNT) * _PLE_CONV_KERNEL
    )
    expected_mtp_routed = float(
        _MTP_LAYERS * _NUM_EXPERTS * SWIGLU_MATS * _MOE_INTER * _HIDDEN_SIZE
    )
    expected_mtp = (
        (expected_qsa_proj + expected_qsa_idx) / float(_FULL_ATTN_LAYERS)
        + expected_mtp_routed
        + (expected_shared + expected_router) / float(_NUM_LAYERS)
        + expected_hc / float(_NUM_LAYERS)
        + float(2 * _HIDDEN_SIZE * _HIDDEN_SIZE)
    )

    assert params.moe_routed_ffn == pytest.approx(expected_routed)
    assert (params.moe_routed_ffn * FP8_BYTES) / UNIT_GIBI == pytest.approx(112.5)
    assert params.moe_shared_ffn == pytest.approx(expected_shared)
    assert params.router == pytest.approx(expected_router)
    assert params.attention == pytest.approx(expected_qsa_proj + expected_qsa_idx)
    assert params.linear_attention == pytest.approx(expected_rec)
    assert params.embedding == pytest.approx(expected_emb)
    assert params.lm_head == pytest.approx(expected_emb)
    assert params.hc == pytest.approx(expected_hc)
    assert params.host_tables == pytest.approx(expected_ple_table + expected_ple_proj)
    assert params.mtp == pytest.approx(expected_mtp)

    # Trunk, +PLE, +MTP totals match safetensors manifest within omitted norms/mixers.
    trunk_params = params.total_params - expected_ple_table - params.mtp
    assert trunk_params == pytest.approx(125.74e9, rel=3e-3)
    assert (trunk_params + expected_ple_table) == pytest.approx(176.94e9, rel=2.5e-3)
    assert params.total_params == pytest.approx(179.55e9, rel=2.5e-3)
    active_excl_embed = params.active_params_per_token - params.embedding
    expected_mtp_active = expected_mtp - float(
        _MTP_LAYERS * (_NUM_EXPERTS - _TOP_K) * SWIGLU_MATS * _HIDDEN_SIZE * _MOE_INTER
    )
    expected_active_excl_embed = (
        expected_qsa_proj
        + expected_qsa_idx
        + expected_rec
        + expected_routed * (float(_TOP_K) / float(_NUM_EXPERTS))
        + expected_shared
        + expected_router
        + expected_hc
        + expected_ple_proj
        + expected_emb
        + expected_mtp_active
    )
    assert active_excl_embed == pytest.approx(expected_active_excl_embed)

    # Unit-dtype weight conservation holds across every host-table residency mode.
    chip = rf.CHIPS["tpu7x"]
    for mode in ("auto", "hbm", "host", "first"):
        offloaded = rf.offloaded_host_table_params(geometry, mode)
        hbm = rf.hbm_breakdown_per_core_bytes(
            geometry,
            UNIT_DTYPES,
            UNIT_PARALLEL,
            rf.SeqKvLayout(0, 0, host_table_residency=mode),
            chip=chip,
        )
        assert abs((params.total_params - offloaded) - hbm.weights) <= UNIT_BYTE_TOL


def _assert_ple_pcie_floors(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    tp8_par: rf.Parallel,
    chip: rf.ChipSpec,
) -> None:
    """Assert PLE residency PCIe H2D and hard_floor_s invariants across modes."""
    shape_host = rf.StepShape(
        batch=_PLE_STEP_BATCH,
        rows_per_seq=1,
        context=_PLE_STEP_CTX,
        host_table_residency="host",
    )
    shape_hbm = replace(shape_host, host_table_residency="hbm")
    shape_auto = replace(shape_host, host_table_residency="auto")
    shape_first = replace(shape_host, host_table_residency="first")
    mods_host = rf.pass_costs(geometry, tp8_par, shape_host, dtypes, chip=chip)
    mod_names = {mod.name for mod in mods_host}
    assert "host_table_ple" in mod_names
    assert "ple" not in mod_names
    fl_host = rf.step_floor(
        geometry, chip, tp8_par, shape_host, rf.FloorOptions(dtypes=dtypes)
    )
    fl_hbm = rf.step_floor(
        geometry, chip, tp8_par, shape_hbm, rf.FloorOptions(dtypes=dtypes)
    )
    fl_auto = rf.step_floor(
        geometry, chip, tp8_par, shape_auto, rf.FloorOptions(dtypes=dtypes)
    )
    fl_first = rf.step_floor(
        geometry, chip, tp8_par, shape_first, rf.FloorOptions(dtypes=dtypes)
    )
    assert fl_host.pcie_s > 0.0
    assert fl_hbm.pcie_s == 0.0
    assert fl_auto.pcie_s == pytest.approx(fl_host.pcie_s)
    assert fl_auto.hard_floor_s == pytest.approx(fl_host.hard_floor_s)
    assert fl_first.pcie_s == 0.0
    assert fl_first.hard_floor_s == pytest.approx(fl_hbm.hard_floor_s)
    assert fl_host.hard_floor_s <= fl_hbm.hard_floor_s
    assert fl_host.hard_floor_s <= fl_host.envelope_floor_s <= fl_host.serial_estimate_s


def _assert_ple_oracle(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
) -> None:
    """Assert PLE 0-based layer ID, table/H2D/state bytes, and PCIe floor exclusion."""
    chip = rf.CHIPS["tpu7x"]
    counts = rf.count_layer_types(geometry)
    assert (counts.gdn, counts.gqa) == (_LINEAR_ATTN_LAYERS, _FULL_ATTN_LAYERS)

    # 1-based HF ple_layer_ids=[2] converts to 0-based index (1,).
    assert geometry.ple_layer_ids == (1,)
    assert len(geometry.host_tables) == _PLE_LAYERS
    ple_spec = geometry.host_tables[0]
    expected_ple_elems = _PLE_SPLIT_PARTS * _PLE_ROWS_PER_PART * _PLE_SHARD_DIM
    assert ple_spec.name == "ple"
    assert ple_spec.layer_ids == (1,)
    assert ple_spec.elem_count == expected_ple_elems
    assert ple_spec.shard_axis == "tp"
    assert ple_spec.h2d_bytes_per_tok == pytest.approx(
        float(_PLE_EMBED_DIM) * FP8_BYTES
    )
    assert ple_spec.h2d_elems_per_tok == pytest.approx(float(_PLE_EMBED_DIM))
    expected_ple_state = (
        float((_PLE_CONV_KERNEL - 1) * _NGRAM_SIZE * (_HIDDEN_SIZE * _HC_COUNT))
        * BF16_BYTES
    )
    assert ple_spec.state_bytes_per_req == pytest.approx(expected_ple_state)

    # Actual fp8_block PLE footprint across hbm/host/auto/first residencies at TP8.
    assert dtypes.w_expert == pytest.approx(_EXPECTED_W_EXPERT_BYTES)
    assert dtypes.w_expert_dtype == "fp8_block"
    assert dtypes.kv == pytest.approx(FP8_BYTES)
    assert dtypes.kv_dtype == "fp8"
    assert dtypes.state == pytest.approx(BF16_BYTES)
    assert dtypes.state_dtype == "bf16"

    tp8_par = rf.Parallel(tp=_TP8, ep=_TP8, moe="ep")
    bd_hbm = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        tp8_par,
        rf.SeqKvLayout(1, 0, host_table_residency="hbm"),
        chip=chip,
    )
    bd_host = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        tp8_par,
        rf.SeqKvLayout(1, 0, host_table_residency="host"),
        chip=chip,
    )
    bd_auto = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        tp8_par,
        rf.SeqKvLayout(1, 0, host_table_residency="auto"),
        chip=chip,
    )
    bd_first = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        tp8_par,
        rf.SeqKvLayout(1, 0, host_table_residency="first"),
        chip=chip,
    )
    ple_total_gib = float(expected_ple_elems) * dtypes.w_expert / UNIT_GIBI
    assert round(ple_total_gib, _PLE_GIB_DIGITS) == pytest.approx(
        _EXPECTED_PLE_TOTAL_GIB
    )
    assert (bd_hbm.weights - bd_host.weights) / UNIT_GIBI == pytest.approx(
        ple_total_gib / float(_TP8), rel=UNIT_BYTE_TOL
    )
    assert round(
        (bd_hbm.weights - bd_host.weights) / UNIT_GIBI, _PLE_CORE_GIB_DIGITS
    ) == pytest.approx(_EXPECTED_PLE_CORE_GIB)
    assert bd_auto.weights == pytest.approx(bd_host.weights)
    assert bd_first.weights == pytest.approx(bd_hbm.weights)

    _assert_ple_pcie_floors(geometry, dtypes, tp8_par, chip)


def _assert_qsa_ring_state_oracle(
    geometry: rf.ModelGeometry,
    geom_no_draft: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    non_ring_state_bytes: float,
) -> None:
    """Assert serving-bound and bf16 QSA raw ring state across target and draft."""
    sparse = geometry.sparse_attn
    assert sparse is not None
    tp1_par = rf.Parallel(tp=1, pp=1)
    kv_layout = rf.SeqKvLayout(1, 1, physical_kv_layout=False, include_mtp_kv=True)
    target_ring = float(len(sparse.kv_source_layer_ids)) * sparse.fixed_state_page_bytes
    with_draft_ring = (
        float(len(sparse.kv_source_layer_ids) + _MTP_LAYERS)
        * sparse.fixed_state_page_bytes
    )
    state_no_draft = rf.hbm_breakdown_per_core_bytes(
        geom_no_draft, dtypes, tp1_par, kv_layout, chip=chip
    ).state
    state_with_draft = rf.hbm_breakdown_per_core_bytes(
        geometry, dtypes, tp1_par, kv_layout, chip=chip
    ).state
    assert state_no_draft == pytest.approx(non_ring_state_bytes + target_ring)
    assert state_with_draft == pytest.approx(non_ring_state_bytes + with_draft_ring)

    bf16_kv_dt = replace(dtypes, kv=BF16_BYTES, kv_dtype="bf16")
    state_bf16_no_draft = rf.hbm_breakdown_per_core_bytes(
        geom_no_draft, bf16_kv_dt, tp1_par, kv_layout, chip=chip
    ).state
    state_bf16_with_draft = rf.hbm_breakdown_per_core_bytes(
        geometry, bf16_kv_dt, tp1_par, kv_layout, chip=chip
    ).state
    assert (state_bf16_no_draft - state_no_draft) == pytest.approx(target_ring)
    assert (state_bf16_with_draft - state_with_draft) == pytest.approx(with_draft_ring)


def _assert_qsa_and_pd_oracle(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
) -> None:
    """Assert QSA compressed KV/ring state, 1L hybrid MTP, and PD transfer bytes."""
    chip = rf.CHIPS["tpu7x"]
    counts = rf.count_layer_types(geometry)
    assert dtypes.kv == pytest.approx(FP8_BYTES)
    assert dtypes.kv_dtype == "fp8"
    assert dtypes.state == pytest.approx(BF16_BYTES)
    assert dtypes.state_dtype == "bf16"
    assert dtypes.conv == pytest.approx(BF16_BYTES)

    # QSA sparse attention: 1024 B main + 64 B compressed K + 8-row raw ring.
    sparse = geometry.sparse_attn
    assert sparse is not None
    assert sparse.kind == "qsa"
    assert sparse.kv_source_layer_ids == _EXPECTED_QSA_LAYER_IDS
    assert sparse.index_source_layer_ids == _EXPECTED_QSA_LAYER_IDS
    expected_main_kv = float(2 * _NUM_KV_HEADS * _HEAD_DIM) * FP8_BYTES
    expected_comp_k = (
        float(_INDEXER_HEAD_DIM) * BF16_BYTES / float(_INDEXER_COMPRESS_RATIO)
    )
    assert sparse.compressed_key_bytes_per_tok == pytest.approx(expected_comp_k)
    assert sparse.fixed_state_page_bytes == pytest.approx(
        float(_QSA_RING_ROWS) * expected_main_kv
    )

    qsa_tp8_b = kv_bytes_per_token_per_layer(
        geometry, dtypes, rf.Parallel(tp=_TP8), "gqa", physical=True, chip=chip
    )
    assert qsa_tp8_b == pytest.approx(expected_main_kv + expected_comp_k)

    # 1L hybrid MTP DraftSpec and PD transfer: 13,056 / 14,144 B/tok + 49 / 50 pages.
    draft = geometry.draft
    assert draft is not None
    assert draft.kind == "mtp"
    assert draft.num_layers == _MTP_LAYERS
    assert draft.layer_kind == "indexed_attention"
    assert draft.num_experts == _NUM_EXPERTS
    assert draft.top_k == _TOP_K
    assert draft.moe_inter == _MOE_INTER
    assert draft.shared_inter == _SHARED_INTER

    tp1_par = rf.Parallel(tp=1, pp=1)
    geom_no_draft = replace(geometry, draft=None, mtp_layers=0)
    pd_no_draft_b = rf.hbm_breakdown_per_core_bytes(
        geom_no_draft,
        dtypes,
        tp1_par,
        rf.SeqKvLayout(1, 1, physical_kv_layout=False),
        chip=chip,
    ).kv
    pd_with_draft_b = rf.hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        tp1_par,
        rf.SeqKvLayout(1, 1, physical_kv_layout=False, include_mtp_kv=True),
        chip=chip,
    ).kv
    assert pd_no_draft_b == pytest.approx(
        float(_FULL_ATTN_LAYERS) * (expected_main_kv + expected_comp_k)
    )
    assert pd_with_draft_b == pytest.approx(
        float(_FULL_ATTN_LAYERS + _MTP_LAYERS) * (expected_main_kv + expected_comp_k)
    )
    assert counts.gdn == _LINEAR_ATTN_LAYERS
    ple_spec = geometry.host_tables[0]
    expected_gdn_state = float(_LINEAR_ATTN_LAYERS) * (
        float(_GDN_V_HEADS * _GDN_HEAD_DIM * _GDN_HEAD_DIM) * BF16_BYTES
        + float(
            (2 * _GDN_K_HEADS * _GDN_HEAD_DIM + _GDN_V_HEADS * _GDN_HEAD_DIM)
            * (_GDN_CONV_KERNEL - 1)
        )
        * BF16_BYTES
    )
    _assert_qsa_ring_state_oracle(
        geometry,
        geom_no_draft,
        dtypes,
        chip,
        expected_gdn_state + ple_spec.state_bytes_per_req,
    )


def _assert_pp8_slicing(geometry: rf.ModelGeometry, dtypes: rf.Dtypes) -> None:
    """Assert PP8 stage slicing places PLE on stage 0 and MTP draft on stage 7."""
    chip = rf.CHIPS["tpu7x"]
    assert dtypes.kv == pytest.approx(FP8_BYTES)
    assert dtypes.state == pytest.approx(BF16_BYTES)
    pp8_par = rf.Parallel(tp=1, pp=_PP8)
    pp8_tp8_par = rf.Parallel(tp=_TP8, ep=_TP8, pp=_PP8, moe="ep")
    opts = rf.FloorOptions(dtypes=dtypes)

    for partition in _PP8_PARTITIONS:
        assert len(partition) == _PP8
        assert sum(partition) == _NUM_LAYERS
        stages: list[rf.ModelGeometry] = []
        cursor = 0
        for count in partition:
            stages.append(stage_slice_geometry(geometry, cursor, cursor + count))
            cursor += count

        # Stage 0 holds 0-indexed PLE layer 1; middle stages hold neither PLE nor draft.
        assert stages[0].ple_layer_ids == (1,)
        assert len(stages[0].host_tables) == _PLE_LAYERS
        assert stages[0].host_tables[0].layer_ids == (1,)
        assert stages[0].draft is None
        for middle in stages[1:-1]:
            assert middle.ple_layer_ids == ()
            assert middle.host_tables == ()
            assert middle.draft is None
        assert stages[-1].ple_layer_ids == ()
        assert stages[-1].host_tables == ()
        assert stages[-1].draft == geometry.draft

        # QSA source layers sum cleanly across all 8 pipeline stages.
        qsa_total = sum(
            len(stage.sparse_attn.kv_source_layer_ids)
            for stage in stages
            if stage.sparse_attn is not None
        )
        assert qsa_total == _FULL_ATTN_LAYERS

        for residency in ("auto", "hbm", "host", "first"):
            assert_pp_stage_weight_conservation(
                geometry,
                stages,
                dtypes,
                pp8_tp8_par,
                rf.SeqKvLayout(
                    1,
                    _PP_CONSERVATION_CTX,
                    physical_kv_layout=True,
                    host_table_residency=residency,
                ),
                chip=chip,
            )

        for prefill_draft in (False, True):
            shape = rf.StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=_PP_PREFILL_TOKS,
                host_table_residency="host",
                prefill_draft=prefill_draft,
            )
            pp_floor = scale_pp_stage_floor(
                geometry, chip, pp8_par, (shape, opts), partition
            )
            assert pp_floor.hard_floor_s > 0.0
            assert pp_floor.hard_floor_s <= pp_floor.envelope_floor_s
            assert pp_floor.envelope_floor_s <= pp_floor.serial_estimate_s


def test_qwen38_flash_next_oracle_ple_and_pp8_slicing() -> None:
    """Verify Qwen3.8-Flash-Next audit, param/PLE/QSA/MTP/PD oracles, and PP8 splits."""
    config = load_locked_config(_FIXTURE_NAME)
    audit = rf.audit_hf_config(config, model_ref=_HF_REPO)
    assert audit.onboarding_tier == "tier0_ready"
    assert audit.model_type_status == "listed"
    assert audit.unmapped_structural_keys == ()
    assert audit.blocking_reasons == ()
    assert audit.geometry is not None
    assert audit.dtypes is not None
    assert audit.geometry.model_id == "qwen4_exp"
    assert audit.dtypes.w_dense == pytest.approx(BF16_BYTES)
    assert audit.dtypes.w_dense_dtype == "bfloat16"
    assert audit.dtypes.w_expert == pytest.approx(_EXPECTED_W_EXPERT_BYTES)
    assert audit.dtypes.w_expert_dtype == "fp8_block"
    assert audit.dtypes.kv == pytest.approx(FP8_BYTES)
    assert audit.dtypes.kv_dtype == "fp8"
    assert audit.dtypes.kv_source == "tpu_serving_bound"
    assert audit.dtypes.state == pytest.approx(BF16_BYTES)
    assert audit.dtypes.state_dtype == "bf16"
    assert audit.dtypes.state_source == "tpu_serving_bound"
    assert audit.dtypes.act == "a8"

    _assert_param_conservation(audit.geometry)
    _assert_ple_oracle(audit.geometry, audit.dtypes)
    _assert_qsa_and_pd_oracle(audit.geometry, audit.dtypes)
    _assert_pp8_slicing(audit.geometry, audit.dtypes)


def test_qwen38_flash_next_gdn_state_serving_bound_vs_raw() -> None:
    """Verify serving_bound=False keeps FP32 GDN state while True halves to BF16."""
    config = load_locked_config(_FIXTURE_NAME)
    geometry = rf.from_hf_config(config, model_ref=_HF_REPO)
    chip = rf.CHIPS["tpu7x"]

    raw_dtypes = rf.dtypes_from_hf_config(config, serving_bound=False)
    assert raw_dtypes.state == pytest.approx(FP32_BYTES)
    assert raw_dtypes.state_dtype == "float32"
    assert raw_dtypes.state_source == "config"
    assert raw_dtypes.kv == pytest.approx(BF16_BYTES)
    assert raw_dtypes.kv_dtype == "bfloat16"
    assert raw_dtypes.kv_source == "default"
    assert raw_dtypes.hf_config_diffs == ()

    sb_dtypes = rf.dtypes_from_hf_config(config, serving_bound=True)
    assert sb_dtypes.state == pytest.approx(BF16_BYTES)
    assert sb_dtypes.state_dtype == "bf16"
    assert sb_dtypes.state_source == "tpu_serving_bound"
    assert sb_dtypes.kv == pytest.approx(FP8_BYTES)
    assert sb_dtypes.kv_dtype == "fp8"
    assert sb_dtypes.kv_source == "tpu_serving_bound"

    diffs_by_field = {diff.field: diff for diff in sb_dtypes.hf_config_diffs}
    assert set(diffs_by_field) == {"kv_dtype", "state_dtype"}
    state_diff = diffs_by_field["state_dtype"]
    assert state_diff.hf_config == "float32 (mamba_ssm_dtype)"
    assert state_diff.effective == "bf16"
    assert state_diff.source == "tpu_serving_bound"

    # Serving bound halves the 36-layer GDN recurrent matrix state from FP32 to BF16.
    tp1_par = rf.Parallel(tp=1, pp=1)
    kv_layout = rf.SeqKvLayout(1, 0, physical_kv_layout=False)
    expected_fp32_gdn_matrix = (
        float(_LINEAR_ATTN_LAYERS * _GDN_V_HEADS * _GDN_HEAD_DIM * _GDN_HEAD_DIM)
        * FP32_BYTES
    )
    expected_bf16_gdn_matrix = _HALF_SCALE * expected_fp32_gdn_matrix
    gdn_only_geom = replace(geometry, sparse_attn=None, host_tables=())
    gdn_fp32_state = rf.hbm_breakdown_per_core_bytes(
        gdn_only_geom,
        replace(raw_dtypes, conv=0.0),
        tp1_par,
        kv_layout,
        chip=chip,
    ).state
    gdn_sb_state = rf.hbm_breakdown_per_core_bytes(
        gdn_only_geom,
        replace(sb_dtypes, conv=0.0),
        tp1_par,
        kv_layout,
        chip=chip,
    ).state
    assert gdn_fp32_state == pytest.approx(expected_fp32_gdn_matrix)
    assert gdn_sb_state == pytest.approx(expected_bf16_gdn_matrix)
    assert gdn_sb_state == pytest.approx(_HALF_SCALE * gdn_fp32_state)

    full_fp32_gdn_state = rf.hbm_breakdown_per_core_bytes(
        geometry,
        replace(sb_dtypes, state=FP32_BYTES, state_dtype="float32"),
        tp1_par,
        kv_layout,
        chip=chip,
    ).state
    full_sb_state = rf.hbm_breakdown_per_core_bytes(
        geometry,
        sb_dtypes,
        tp1_par,
        kv_layout,
        chip=chip,
    ).state
    assert (full_fp32_gdn_state - full_sb_state) == pytest.approx(
        expected_bf16_gdn_matrix
    )


def test_qwen38_flash_next_scaling_and_serving_invariants() -> None:
    """Verify QSA long-context HBM savings, MTP toggle, and end-to-end solve bounds."""
    config = load_locked_config(_FIXTURE_NAME)
    geometry = rf.from_hf_config(config, model_ref=_HF_REPO)
    dtypes = rf.dtypes_from_hf_config(config)
    assert dtypes.kv == pytest.approx(FP8_BYTES)
    assert dtypes.state == pytest.approx(BF16_BYTES)
    chip = rf.CHIPS["tpu7x"]
    tp8_par = rf.Parallel(tp=_TP8, ep=_TP8, moe="ep")

    # Bounded QSA context (2048) reads strictly less HBM KV than dense GQA at 32k.
    dense_geom = replace(geometry, sparse_attn=None)
    long_shape = rf.StepShape(
        batch=4, rows_per_seq=1, context=_LONG_CTX, host_table_residency="hbm"
    )
    qsa_floor = rf.step_floor(
        geometry, chip, tp8_par, long_shape, rf.FloorOptions(dtypes=dtypes)
    )
    dense_floor = rf.step_floor(
        dense_geom, chip, tp8_par, long_shape, rf.FloorOptions(dtypes=dtypes)
    )
    assert qsa_floor.hbm_s < dense_floor.hbm_s

    # Disabling MTP via HF override clears DraftSpec cleanly.
    no_mtp_cfg = override_locked_config(
        _FIXTURE_NAME, {"text_config": {"mtp_num_hidden_layers": 0}}
    )
    no_mtp_geom = rf.from_hf_config(no_mtp_cfg, model_ref=_HF_REPO)
    assert no_mtp_geom.draft is None
    assert no_mtp_geom.mtp_layers == 0

    # End-to-end mixed and disaggregated solve satisfy physical bound <= estimate.
    for residency in ("hbm", "host"):
        scenario = rf.TrafficScenario(
            name=f"qwen38_mixed_{residency}",
            isl=4096,
            osl=512,
            prefix_hit_rate=0.5,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(16,),
            kv_working_set_turns=1.0,
            host_table_residency=residency,
        )
        plan = rf.solve_serving_plan(
            geometry,
            dtypes,
            chip,
            scenario,
            rf.SolveOptions(
                max_chips=4,
                mode="mixed",
            ),
        )
        assert plan.candidates
        for candidate in plan.candidates:
            assert candidate.bound_ttft_ms <= candidate.est_ttft_ms + UNIT_BYTE_TOL
            assert candidate.bound_tpot_ms <= candidate.est_tpot_ms + UNIT_BYTE_TOL

    disagg_scenario = rf.TrafficScenario(
        name="qwen38_disagg_hbm",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.5,
        accept_len=2.3,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
        spec_tokens=3,
        host_table_residency="hbm",
        prefill_draft=True,
    )
    disagg_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        disagg_scenario,
        rf.SolveOptions(
            max_chips=8,
            mode="disagg",
            include_pairs=True,
        ),
    )
    assert disagg_plan.candidates
    for candidate in disagg_plan.candidates:
        assert candidate.bound_ttft_ms <= candidate.est_ttft_ms + UNIT_BYTE_TOL
        assert candidate.bound_tpot_ms <= candidate.est_tpot_ms + UNIT_BYTE_TOL


def test_qwen38_flash_next_cli_inspect_and_solve_smoke(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI inspect and solve JSON smoke outputs for Qwen3.8-Flash-Next."""
    cfg_path = str(FIXTURES_DIR / _FIXTURE_NAME)
    inspect_payload = run_cli_json(capsys, ["inspect", "--config", cfg_path])
    assert isinstance(inspect_payload, dict)
    assert inspect_payload["onboarding_tier"] == "tier0_ready"
    assert inspect_payload["canonical_id"] == "qwen4_exp"
    assert inspect_payload["unmapped_structural_keys"] == []
    assert inspect_payload["dtypes"]["w_expert_dtype"] == "fp8_block"
    assert inspect_payload["dtypes"]["kv_dtype"] == "fp8"
    assert inspect_payload["dtypes"]["state_dtype"] == "bf16"

    solve_payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            cfg_path,
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
        ],
    )
    assert isinstance(solve_payload, dict)
    assert solve_payload["candidates"]
    assert solve_payload["dtypes"]["kv_dtype"] == "fp8"
    assert solve_payload["dtypes"]["state_dtype"] == "bf16"
    diff_fields = {diff["field"] for diff in solve_payload["dtypes"]["hf_config_diffs"]}
    assert diff_fields == {"kv_dtype", "state_dtype"}
    recommended = solve_payload["recommended"]
    assert isinstance(recommended, dict)
    assert recommended["bound_ttft_ms"] <= recommended["est_ttft_ms"] + UNIT_BYTE_TOL
    assert recommended["bound_tpot_ms"] <= recommended["est_tpot_ms"] + UNIT_BYTE_TOL


def test_qwen38_flash_qsa_ring_page_scales_with_kv_heads() -> None:
    """Verify QSA fixed_state_page_bytes scales linearly with num_key_value_heads."""
    base_cfg = load_locked_config(_FIXTURE_NAME)
    base_geom = rf.from_hf_config(base_cfg, model_ref=_HF_REPO)
    doubled_cfg = override_locked_config(
        _FIXTURE_NAME,
        {"text_config": {"num_key_value_heads": _OVERRIDE_KV_HEADS}},
    )
    doubled_geom = rf.from_hf_config(doubled_cfg, model_ref=_HF_REPO)
    assert base_geom.sparse_attn is not None
    assert doubled_geom.sparse_attn is not None
    assert doubled_geom.sparse_attn.fixed_state_page_bytes == pytest.approx(
        _DOUBLED_PAGE_SCALE * base_geom.sparse_attn.fixed_state_page_bytes
    )


@pytest.mark.parametrize(
    ("text_patch", "expected_comp_key_bytes", "expected_draft_kind"),
    [
        (
            {"indexer_head_dim": 0},
            float(_HEAD_DIM) * BF16_BYTES / float(_INDEXER_COMPRESS_RATIO),
            "mtp",
        ),
        (
            {
                "kv_lora_rank": _FALLBACK_KV_LORA_RANK,
                "layer_types": ["gqa"] * _NUM_LAYERS,
                "full_attention_interval": None,
            },
            None,
            "mtp",
        ),
        (
            {
                "layer_types": ["linear_attention"] * _NUM_LAYERS,
                "full_attention_interval": None,
            },
            None,
            "mtp",
        ),
        (
            {"mtp": {}},
            float(_INDEXER_HEAD_DIM) * BF16_BYTES / float(_INDEXER_COMPRESS_RATIO),
            None,
        ),
    ],
)
def test_qwen38_flash_qsa_and_mtp_fallbacks(
    text_patch: dict[str, object],
    expected_comp_key_bytes: float | None,
    expected_draft_kind: str | None,
) -> None:
    """Verify QSA fallback dims/disabling and empty mtp block handling."""
    cfg = load_locked_config(_FIXTURE_NAME)
    raw_text = cfg["text_config"]
    assert isinstance(raw_text, Mapping)
    patched_cfg = {**cfg, "text_config": {**dict(raw_text), **text_patch}}
    geom = rf.from_hf_config(patched_cfg, model_ref=_HF_REPO)
    if expected_comp_key_bytes is not None:
        assert geom.sparse_attn is not None
        assert geom.sparse_attn.kind == "qsa"
        assert geom.sparse_attn.compressed_key_bytes_per_tok == pytest.approx(
            expected_comp_key_bytes
        )
    else:
        assert geom.sparse_attn is None
    if expected_draft_kind is not None:
        assert geom.draft is not None
        assert geom.draft.kind == expected_draft_kind
    else:
        assert geom.draft is None
        assert geom.mtp_layers == _MTP_LAYERS


@pytest.mark.parametrize(
    ("text_patch", "match"),
    [
        ({"split_ngram_parts": _INVALID_SPLIT_NGRAM_PARTS}, "split_ngram_parts"),
        ({"ple_embed_dim": _INVALID_PLE_EMBED_DIM}, "divisible by"),
        ({"indexer_compress_ratio": 0}, "indexer_compress_ratio"),
        ({"indexer_kv_heads": 0}, "indexer_kv_heads"),
        (
            {"make_ngram_vocab_size_divisible_by": 0},
            "make_ngram_vocab_size_divisible_by",
        ),
        ({"ple_conv_kernel_size": -1}, "ple_conv_kernel_size"),
        (
            {"mtp": {"layer_types": ["full_attention", "unknown_attn"]}},
            "mtp.layer_types",
        ),
        (
            {"mtp": {"layer_types": ["full_attention", "linear_attention"]}},
            "mtp.layer_types",
        ),
        ({"mtp": {"layer_types": []}}, "mtp.layer_types"),
    ],
)
def test_qwen38_flash_fail_closed_ple_validation(
    text_patch: dict[str, object],
    match: str,
) -> None:
    """Verify invalid QSA, PLE, and MTP draft layer_types fail closed."""
    bad_cfg = override_locked_config(_FIXTURE_NAME, {"text_config": text_patch})
    with pytest.raises(ValueError, match=match):
        rf.from_hf_config(bad_cfg, model_ref=_HF_REPO)


def test_qsa_indexer_head_dim_zero_consistent_weights_and_kv() -> None:
    """Verify indexer_head_dim=0 resolves consistently across weights, FLOPs, and KV."""
    patched_cfg = override_locked_config(
        _FIXTURE_NAME, {"text_config": {"indexer_head_dim": 0}}
    )
    geom = rf.from_hf_config(patched_cfg, model_ref=_HF_REPO)
    dtypes = rf.dtypes_from_hf_config(patched_cfg)
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=8, ep=8, moe="ep", ranks_per_chip=chip.cores_per_chip)
    assert geom.sparse_attn is not None
    assert geom.sparse_attn.kind == "qsa"
    assert geom.index_head_dim == geom.head_dim
    assert geom.sparse_attn.compressed_key_bytes_per_tok == pytest.approx(
        float(geom.head_dim) * BF16_BYTES / float(_INDEXER_COMPRESS_RATIO)
    )
    # Indexer projection weights and score FLOPs must be non-zero when KV is charged.
    no_idx_geom = replace(geom, index_head_dim=0, index_n_heads=0)
    w_with = rf.hbm_breakdown_per_core_bytes(
        geom, dtypes, parallel, rf.SeqKvLayout(0, 0), chip=chip
    ).weights
    w_without = rf.hbm_breakdown_per_core_bytes(
        no_idx_geom, dtypes, parallel, rf.SeqKvLayout(0, 0), chip=chip
    ).weights
    assert w_with > w_without


def test_qsa_indexer_flops_compress_ratio_and_ple_duplicates_across_scopes() -> None:
    """QSA indexer FLOPs divide by compress_ratio=4; PLE checks dupes and root."""
    cfg = load_locked_config(_FIXTURE_NAME)
    geom = rf.from_hf_config(cfg)
    dtypes = rf.dtypes_from_hf_config(cfg)
    chip = rf.CHIPS["tpu7x"]
    assert geom.sparse_attn is not None

    # Compare compress_ratio=4 against compress_ratio=1 at decode ctx > budget.
    ratio_four = 4
    assert geom.sparse_attn.sparse_block_size == ratio_four
    geom_ratio1 = replace(
        geom, sparse_attn=replace(geom.sparse_attn, sparse_block_size=1)
    )
    par = rf.Parallel(tp=8, moe="ep", ep=8)
    decode_batch = 64
    decode_ctx = 16384
    shape = rf.StepShape(batch=decode_batch, rows_per_seq=1, context=decode_ctx)
    mods_r4 = rf.pass_costs(geom, par, shape, dtypes, chip=chip)
    mods_r1 = rf.pass_costs(geom_ratio1, par, shape, dtypes, chip=chip)
    attn_r4 = next(m for m in mods_r4 if m.name == "gqa")
    attn_r1 = next(m for m in mods_r1 if m.name == "gqa")
    delta_fp8 = attn_r1.fp8_flops - attn_r4.fp8_flops
    n_idx_layers = len(geom.sparse_attn.index_source_layer_ids)
    expected_full_idx_flops = (
        float(decode_batch * decode_ctx)
        * 2.0
        * float(geom.index_head_dim)
        * float(n_idx_layers)
        * float(geom.index_n_heads)
    )
    expected_reduction = expected_full_idx_flops * (1.0 - 1.0 / float(ratio_four))
    assert delta_fp8 == pytest.approx(expected_reduction, rel=1e-9)

    # Duplicate ple_layer_ids must raise ValueError.
    text_cfg = dict(cfg["text_config"])
    dup_cfg = {**cfg, "text_config": {**text_cfg, "ple_layer_ids": [2, 2]}}
    with pytest.raises(ValueError, match="Duplicate ple_layer_ids"):
        rf.from_hf_config(dup_cfg)

    # Root-level ple_embed_dim is picked up when text_config omits it.
    ple_dim_val = text_cfg.pop("ple_embed_dim")
    root_ple_cfg = {**cfg, "ple_embed_dim": ple_dim_val, "text_config": text_cfg}
    root_geom = rf.from_hf_config(root_ple_cfg)
    assert root_geom.ple_dim == geom.ple_dim


def test_mtp_linear_attention_layer_type_fails_closed() -> None:
    """Verify uniform linear_attention MTP draft layer types fail closed."""
    bad_cfg = override_locked_config(
        _FIXTURE_NAME,
        {"text_config": {"mtp": {"layer_types": ["linear_attention"]}}},
    )
    with pytest.raises(ValueError, match=r"mtp\.layer_types"):
        rf.from_hf_config(bad_cfg, model_ref=_HF_REPO)


def test_qsa_indexer_kv_heads_scales_both_kv_and_indexer_weights() -> None:
    """Verify QSA indexer_kv_heads scales compressed KV bytes and weight elems."""
    cfg_kv1 = override_locked_config(
        _FIXTURE_NAME, {"text_config": {"indexer_kv_heads": 1}}
    )
    cfg_kv2 = override_locked_config(
        _FIXTURE_NAME, {"text_config": {"indexer_kv_heads": 2}}
    )
    geom_kv1 = rf.from_hf_config(cfg_kv1, model_ref=_HF_REPO)
    geom_kv2 = rf.from_hf_config(cfg_kv2, model_ref=_HF_REPO)
    dtypes = rf.dtypes_from_hf_config(cfg_kv1)
    assert geom_kv1.sparse_attn is not None
    assert geom_kv2.sparse_attn is not None
    assert geom_kv2.sparse_attn.compressed_key_bytes_per_tok == pytest.approx(
        2.0 * geom_kv1.sparse_attn.compressed_key_bytes_per_tok
    )

    tp1_par = rf.Parallel(tp=1, pp=1)
    chip = rf.CHIPS["tpu7x"]
    elems_kv1 = sparse_gqa_index_layer_weight_elems(geom_kv1, tp=1)
    elems_kv2 = sparse_gqa_index_layer_weight_elems(geom_kv2, tp=1)
    expected_elem_delta = float(geom_kv1.hidden * geom_kv1.index_head_dim)
    assert elems_kv2 - elems_kv1 == pytest.approx(expected_elem_delta)

    w1 = rf.hbm_breakdown_per_core_bytes(
        geom_kv1, dtypes, tp1_par, rf.SeqKvLayout(0, 0), chip=chip
    ).weights
    w2 = rf.hbm_breakdown_per_core_bytes(
        geom_kv2, dtypes, tp1_par, rf.SeqKvLayout(0, 0), chip=chip
    ).weights
    n_idx_layers = len(geom_kv1.sparse_attn.index_source_layer_ids)
    assert geom_kv1.draft is not None
    draft_idx_layers = geom_kv1.draft.num_layers
    mtp_w_dense = resolve_mtp_dtypes(dtypes).w_dense
    expected_w_delta = expected_elem_delta * (
        float(n_idx_layers) * dtypes.w_dense + float(draft_idx_layers) * mtp_w_dense
    )
    assert w2 - w1 == pytest.approx(expected_w_delta)


def test_qwen38_include_mtp_kv_false_omits_draft_kv_and_ring_state() -> None:
    """Verify include_mtp_kv=False drops both Qwen3.8 draft KV and QSA ring state."""
    config = load_locked_config(_FIXTURE_NAME)
    geometry = rf.from_hf_config(config, model_ref=_HF_REPO)
    geom_no_draft = replace(geometry, draft=None, mtp_layers=0)
    dtypes = rf.dtypes_from_hf_config(config)
    chip = rf.CHIPS["tpu7x"]
    tp1_par = rf.Parallel(tp=1, pp=1)

    layout_off = rf.SeqKvLayout(
        _PLE_STEP_BATCH, _PLE_STEP_CTX, physical_kv_layout=False, include_mtp_kv=False
    )
    layout_on = replace(layout_off, include_mtp_kv=True)
    bd_off = rf.hbm_breakdown_per_core_bytes(
        geometry, dtypes, tp1_par, layout_off, chip=chip
    )
    bd_no_draft = rf.hbm_breakdown_per_core_bytes(
        geom_no_draft, dtypes, tp1_par, layout_off, chip=chip
    )
    bd_on = rf.hbm_breakdown_per_core_bytes(
        geometry, dtypes, tp1_par, layout_on, chip=chip
    )

    assert bd_off.kv == pytest.approx(bd_no_draft.kv)
    assert bd_off.state == pytest.approx(bd_no_draft.state)
    assert bd_on.kv > bd_off.kv
    assert bd_on.state > bd_off.state


def test_qwen38_ple_pcie_h2d_tracks_expert_dtype_and_pp_conserves_h2d_elems() -> None:
    """Verify PLE PCIe H2D and lookup scale with w_expert while fixed tables hold."""
    config = load_locked_config(_FIXTURE_NAME)
    geometry = rf.from_hf_config(config, model_ref=_HF_REPO)
    base_dt = rf.dtypes_from_hf_config(config)
    bf16_dt = replace(base_dt, w_expert=BF16_BYTES, w_expert_dtype="bf16")
    nvfp4_dt = replace(base_dt, w_expert=NVFP4_BYTES, w_expert_dtype="nvfp4")
    chip = rf.CHIPS["tpu7x"]
    tp8_par = rf.Parallel(tp=_TP8, ep=_TP8, moe="ep")
    ple_spec = geometry.host_tables[0]

    assert host_table_h2d_bytes_per_tok(ple_spec, base_dt) == pytest.approx(
        float(_PLE_EMBED_DIM) * host_table_elem_bytes(ple_spec, base_dt)
    )
    assert host_table_h2d_bytes_per_tok(ple_spec, bf16_dt) == pytest.approx(
        float(_PLE_EMBED_DIM) * BF16_BYTES
    )
    assert host_table_h2d_bytes_per_tok(ple_spec, nvfp4_dt) == pytest.approx(
        float(_PLE_EMBED_DIM) * NVFP4_BYTES
    )

    host_shape = rf.StepShape(
        batch=_PLE_STEP_BATCH,
        rows_per_seq=1,
        context=_PLE_STEP_CTX,
        host_table_residency="host",
    )
    fl_base = rf.step_floor(
        geometry, chip, tp8_par, host_shape, rf.FloorOptions(dtypes=base_dt)
    )
    fl_bf16 = rf.step_floor(
        geometry, chip, tp8_par, host_shape, rf.FloorOptions(dtypes=bf16_dt)
    )
    assert fl_bf16.pcie_s / fl_base.pcie_s == pytest.approx(
        BF16_BYTES / _EXPECTED_W_EXPERT_BYTES
    )

    hbm_shape = replace(host_shape, host_table_residency="hbm")
    mods_base = rf.pass_costs(geometry, tp8_par, hbm_shape, base_dt, chip=chip)
    mods_bf16 = rf.pass_costs(geometry, tp8_par, hbm_shape, bf16_dt, chip=chip)
    ple_hbm_base = next(mod for mod in mods_base if mod.name == "host_table_ple")
    ple_hbm_bf16 = next(mod for mod in mods_bf16 if mod.name == "host_table_ple")
    assert ple_hbm_bf16.hbm_bytes > ple_hbm_base.hbm_bytes

    fixed_spec = rf.HostTableSpec(
        name="fixed_engram",
        layer_ids=(1,),
        elem_count=1024,
        fixed_elem_bytes=_FIXED_HOST_ELEM_BYTES,
        table_dtype_role="w_dense",
        h2d_bytes_per_tok=_FIXED_HOST_H2D_BYTES * _FIXED_HOST_ELEM_BYTES,
        h2d_elems_per_tok=_FIXED_HOST_H2D_ELEMS,
    )
    assert host_table_h2d_bytes_per_tok(fixed_spec, bf16_dt) == pytest.approx(
        _FIXED_HOST_H2D_BYTES * _FIXED_HOST_ELEM_BYTES
    )

    # Multi-layer PLE conserves h2d_elems_per_tok across PP4 stages.
    multi_cfg = override_locked_config(
        _FIXTURE_NAME, {"text_config": {"ple_layer_ids": _MULTI_PLE_LAYER_IDS}}
    )
    multi_geom = rf.from_hf_config(multi_cfg, model_ref=_HF_REPO)
    stages: list[rf.ModelGeometry] = []
    pos = 0
    for count in _PP4_UNIFORM_PARTITION:
        stages.append(stage_slice_geometry(multi_geom, pos, pos + count))
        pos += count
    sliced_elems = sum(
        spec.h2d_elems_per_tok for stage in stages for spec in stage.host_tables
    )
    assert sliced_elems == pytest.approx(
        sum(spec.h2d_elems_per_tok for spec in multi_geom.host_tables)
    )


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        (
            {"text_config": {"indexer_budget": _NEGATIVE_INDEXER_BUDGET}},
            "indexer_budget",
        ),
        (
            {
                "text_config": {
                    "mtp": {"layer_types": ["full_attention", "full_attention"]}
                }
            },
            r"mtp\.layer_types",
        ),
        ({"text_config": {"ple_embed_dim": _NEGATIVE_PLE_DIM}}, "ple_embed_dim"),
        ({"text_config": {"ple_dim": _NEGATIVE_PLE_DIM}}, "ple_embed_dim"),
        ({"text_config": {"per_layer_input_dim": _NEGATIVE_PLE_DIM}}, "ple_embed_dim"),
        ({"ple_embed_dim": _NEGATIVE_PLE_DIM}, "ple_embed_dim"),
    ],
)
def test_qwen38_fail_closed_indexer_budget_mtp_len_and_neg_ple_dim(
    patch: dict[str, object],
    match: str,
) -> None:
    """Verify invalid indexer_budget, mtp.layer_types len, and negative PLE dim fail."""
    bad_cfg = override_locked_config(_FIXTURE_NAME, patch)
    with pytest.raises(ValueError, match=match):
        rf.from_hf_config(bad_cfg, model_ref=_HF_REPO)


def test_qwen38_modules_to_not_convert_mtp_scope_and_modules_to_convert_audit() -> None:
    """Verify Qwen3.8 MTP ignore scope and modules_to_convert fail-closed audit."""
    cfg = load_locked_config(_FIXTURE_NAME)
    qcfg = cfg["quantization_config"]
    assert isinstance(qcfg, Mapping)
    mnc = qcfg["modules_to_not_convert"]
    assert isinstance(mnc, list)
    assert all(
        _mtp_ignore_scope(str(entry), _NUM_LAYERS) == "none"
        for entry in mnc
        if "mtp" in str(entry)
    )
    attn_ignored, _, _, mtp_scope = _extract_ignored_modules(
        qcfg, num_layers=_NUM_LAYERS
    )
    assert attn_ignored is True
    assert mtp_scope == "none"

    dtypes = rf.dtypes_from_hf_config(cfg)
    assert dtypes.w_mtp_scope is None
    mtp_dt = resolve_mtp_dtypes(dtypes)
    assert mtp_dt.w_expert_dtype == "fp8_block"
    assert mtp_dt.w_expert == pytest.approx(_EXPECTED_W_EXPERT_BYTES)
    assert mtp_dt.w_dense_dtype == "bfloat16"
    assert mtp_dt.w_aux_dtype == "bfloat16"
    assert ffn_dense_weight_bytes(mtp_dt) == pytest.approx(BF16_BYTES)

    # Non-host-table modules_to_convert must fail closed instead of tier0_ready.
    for fixture_name in (_FIXTURE_NAME, "qwen3_5_397b_fp8.json"):
        bad_cfg = override_locked_config(
            fixture_name,
            {
                "quantization_config": {
                    "modules_to_convert": list(_INVALID_CONVERT_MODULES)
                }
            },
        )
        bad_audit = rf.audit_hf_config(bad_cfg)
        assert bad_audit.onboarding_tier == "tier1_config_needed"
        assert any(
            "modules_to_convert" in reason for reason in bad_audit.blocking_reasons
        )

    # Malformed non-sequence modules_to_convert also fails closed.
    bad_type_cfg = override_locked_config(
        _FIXTURE_NAME, {"quantization_config": {"modules_to_convert": 123}}
    )
    bad_type_audit = rf.audit_hf_config(bad_type_cfg, model_ref=_HF_REPO)
    assert bad_type_audit.onboarding_tier == "tier1_config_needed"
