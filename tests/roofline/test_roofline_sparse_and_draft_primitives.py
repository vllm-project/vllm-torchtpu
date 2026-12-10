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
"""Pure-physics unit tests for sparse, host-table, draft, and 4-bit KV primitives."""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import re
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline import test_model_lockin
from tests.roofline.conftest import (
    FIXTURES_DIR,
    load_locked_bundle,
    load_locked_config,
    make_scenario,
)
from vllm_torchtpu.roofline import (
    cli,
    emit,
    memory,
    modules,
    occupancy,
    schema,
    step,
)
from vllm_torchtpu.roofline import crossover as rf_crossover
from vllm_torchtpu.roofline.collectives import eval_link_subset_bound_s
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    FP4_BYTES,
    FP8_BYTES,
    FP32_BYTES,
    INT4_INDEX_SCALE_BYTES,
    KV_DTYPE_BYTES,
    MXFP4_BYTES,
    MXFP8_BYTES,
    NVFP4_BYTES,
    UNIT_GIGA,
    UNIT_MILLIS_PER_SECOND,
    WEIGHT_DTYPE_BYTES,
)
from vllm_torchtpu.roofline.crossover import (
    _build_mixed_kv_geometry,
    _build_solve_context_for_crossover,
    _KvLookupOptions,
    _KvPartsLookup,
)
from vllm_torchtpu.roofline.geometry import (
    DraftSpec,
    HostTableSpec,
    ModelIdentity,
    SparseAttnSpec,
    _extract_geometry_for_identity,
    draft_layer_geometry,
    host_table_hbm_fraction,
    slice_geometry_layers,
)
from vllm_torchtpu.roofline.memory import _compute_w_head, _compute_w_host_tables
from vllm_torchtpu.roofline.modules import (
    _ced_replay_shape,
    kv_bytes_per_token_per_layer,
    resolve_mtp_dtypes,
)
from vllm_torchtpu.roofline.partition import (
    _merge_stage_floors,
    _pp_handoff_mods,
    _stage_handoff_shape,
    combine_modules,
    pp_stage_per_stage_breakdowns,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.solver import (
    _build_prefill_option,
    _context_to_bound_input,
    _decode_capacity_profile,
    _decode_unit_capacity_rate,
    _disagg_capacity_work_bound,
    _DisaggDecodeState,
    _eval_chunk_step_floor_for_count,
    _eval_pp_bound_decode_cycle,
    _eval_pp_decode_floor_times,
    _eval_unpadded_prefill_buckets_with_pcie,
    _mixed_capacity_work_bound,
    _pp_chunk_interval_lower_bound,
    _PpDecodeQuery,
    _prefill_unit_capacity_rate,
    _PrefillOption,
    _SolveContext,
    _stage_steady_state_cap,
)
from vllm_torchtpu.roofline.step import (
    UnpaddedFloorOptions,
    _eval_unpadded_modules,
    unpadded_strict_resource_buckets_with_pcie,
)

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_UNIT_BYTE_TOL = 1e-6
_MXFP8_EXPECTED = 1.0 + 1.0 / 32.0
_UE8M0_32X32_EXPECTED = FP8_BYTES + FP8_BYTES / (32.0 * 32.0)
_UE8M0_128X128_EXPECTED = FP8_BYTES + FP8_BYTES / (128.0 * 128.0)
_MSA_FP8_H1 = 640.0
_MSA_FP8_H2 = 640.0
_MSA_FP8_H4 = 1152.0
_MSA_INT4_H1 = 204.0
_MSA_INT4_H2 = 340.0
_MSA_INT4_H4 = 612.0
_CSA2_IDX_BYTES = 132.0
_CSA2_SWA_BYTES = 1024.0
_QSA_MAIN_BYTES = 1024.0
_QSA_COMP_K_BYTES = 128.0
_QSA_TOTAL_BYTES = 1152.0
_HOST_TABLE_L0_ELEMS = 10_000_000
_HOST_TABLE_L1_ELEMS = 12_000_000
_HOST_TABLE_PROJ_ELEMS = 500_000
_HOST_TABLE_H2D_PER_LAYER = 6336.0
_HOST_TABLE_STATE_BYTES = 184_320.0
_UE8M0_SCALE_RATIO = 1.0 / 32.0
_QSA_FIXED_STATE_BYTES = 524_288.0
_TP_SHARDED_HOST_H2D_BYTES = 1024.0
_TP_SHARDED_HOST_ELEMS = 8_000_000
_INT4_PTH_SCALE_BYTES_PER_HEAD = 8.0
_MARKOV_RANK = 256
_MARKOV_SPEC_K = 7
_CSA2_COMPRESS_RATIO = 0.5
_LEGACY_BUCKET_COUNT = 4
_DRAFT_SWA_WINDOW = 1024
_UNIT_DTYPES = rf.Dtypes(
    w_dense=1.0,
    w_expert=1.0,
    w_aux=1.0,
    kv=1.0,
    state=1.0,
    conv=1.0,
    router=1.0,
    lm_head=1.0,
)
_UNIT_PARALLEL = rf.Parallel(tp=1, pp=1, ep=1, moe="tp_slice")


def _base_msa_geometry() -> rf.ModelGeometry:
    """Build a compact MSA geometry mirroring 4-KV-head sparse attention."""
    sparse = rf.SparseAttnSpec(
        kind="msa",
        kv_source_layer_ids=(0, 1, 2, 3),
        index_source_layer_ids=(0, 1, 2, 3),
        sparse_block_size=128,
        sparse_topk_blocks=16,
        sparse_local_block=1,
        dcp_span="tp",
    )
    return rf.ModelGeometry(
        hidden=1024,
        num_layers=4,
        layer_types=("sparse_gqa",) * 4,
        num_heads=64,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        vocab=32000,
        mtp_layers=0,
        index_n_heads=4,
        index_head_dim=128,
        sparse_attn=sparse,
    )


def _base_csa2_geometry() -> rf.ModelGeometry:
    """Build a compact CSA2 geometry with o_lora_rank, SWA, and CED boundary."""
    sparse = rf.SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 2, 3),
        candidate_scan_cap=16384,
        index_record_bytes=_CSA2_IDX_BYTES,
        ced_boundary=2,
        swa_bytes_per_tok=_CSA2_SWA_BYTES,
        o_lora_rank=256,
        o_groups=4,
    )
    return rf.ModelGeometry(
        hidden=1024,
        num_layers=4,
        layer_types=("csa2",) * 4,
        num_heads=16,
        num_kv_heads=1,
        head_dim=512,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=16,
        top_k=2,
        moe_inter=512,
        shared_inter=512,
        vocab=32000,
        mtp_layers=0,
        q_lora_rank=256,
        qk_rope_head_dim=64,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=512,
        sliding_window=128,
        sparse_attn=sparse,
    )


def _base_qsa_geometry() -> rf.ModelGeometry:
    """Build a compact QSA geometry with compressed keys and raw ring state."""
    sparse = rf.SparseAttnSpec(
        kind="qsa",
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 3),
        compressed_key_bytes_per_tok=_QSA_COMP_K_BYTES,
        fixed_state_page_bytes=524_288.0,
    )
    return rf.ModelGeometry(
        hidden=1024,
        num_layers=4,
        layer_types=(
            "linear_attention",
            "indexed_attention",
            "linear_attention",
            "indexed_attention",
        ),
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        attn_output_gate=True,
        linear_k_heads=8,
        linear_v_heads=16,
        linear_k_dim=128,
        linear_v_dim=128,
        conv_kernel=4,
        num_experts=16,
        top_k=2,
        moe_inter=512,
        shared_inter=512,
        vocab=32000,
        mtp_layers=0,
        qsa_budget=2048,
        index_n_heads=4,
        index_head_dim=128,
        sparse_attn=sparse,
    )


def test_sparse_attn_indexer_and_int4_kv_bytes() -> None:
    """Verify MSA int4/FP8 KV bytes, CSA2 indexer/SWA/o_lora, and QSA compression."""
    assert KV_DTYPE_BYTES[rf.INT4_PER_TOKEN_HEAD_KV_DTYPE] == pytest.approx(FP4_BYTES)
    assert WEIGHT_DTYPE_BYTES["mxfp8"] == pytest.approx(_MXFP8_EXPECTED)
    assert pytest.approx(_MXFP8_EXPECTED) == rf.MXFP8_BYTES

    msa_geom = _base_msa_geometry()
    fp8_dtypes = rf.Dtypes(kv=FP8_BYTES, kv_dtype="fp8")
    int4_dtypes = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    chip = rf.CHIPS["tpu7x"]

    # MSA per-token per-layer bytes across TP8 / DCP{1,2,4,8}.
    expected_fp8 = [
        (rf.Parallel(tp=8, kv_split=1), _MSA_FP8_H1),
        (rf.Parallel(tp=8, kv_split=2), _MSA_FP8_H1),
        (rf.Parallel(tp=8, kv_split=4), _MSA_FP8_H2),
        (rf.Parallel(tp=8, kv_split=8), _MSA_FP8_H4),
    ]
    for parallel, expected_bytes in expected_fp8:
        actual = kv_bytes_per_token_per_layer(
            msa_geom, fp8_dtypes, parallel, "gqa", physical=True, chip=chip
        )
        assert actual == pytest.approx(expected_bytes)

    expected_int4 = [
        (rf.Parallel(tp=8, kv_split=1), _MSA_INT4_H1),
        (rf.Parallel(tp=8, kv_split=2), _MSA_INT4_H1),
        (rf.Parallel(tp=8, kv_split=4), _MSA_INT4_H2),
        (rf.Parallel(tp=8, kv_split=8), _MSA_INT4_H4),
    ]
    for parallel, expected_bytes in expected_int4:
        actual = kv_bytes_per_token_per_layer(
            msa_geom, int4_dtypes, parallel, "gqa", physical=True, chip=chip
        )
        assert actual == pytest.approx(expected_bytes)

    # Bounded sparse attention beats dense GQA KV traffic at long context.
    dense_geom = replace(msa_geom, sparse_attn=None, layer_types=("gqa",) * 4)
    long_shape = rf.StepShape(batch=4, rows_per_seq=1, context=32768)
    par_tp8 = rf.Parallel(tp=8, kv_split=1)
    msa_floor = rf.step_floor(
        msa_geom, chip, par_tp8, long_shape, rf.FloorOptions(dtypes=fp8_dtypes)
    )
    dense_floor = rf.step_floor(
        dense_geom, chip, par_tp8, long_shape, rf.FloorOptions(dtypes=fp8_dtypes)
    )
    assert msa_floor.hbm_s < dense_floor.hbm_s
    assert msa_floor.hard_floor_s <= msa_floor.envelope_floor_s
    assert msa_floor.envelope_floor_s <= msa_floor.serial_estimate_s

    # CSA2 132 B indexer + 1024 B SWA window.
    csa_geom = _base_csa2_geometry()
    csa_kv_bd = rf.hbm_breakdown_per_core_bytes(
        csa_geom, fp8_dtypes, _UNIT_PARALLEL, rf.SeqKvLayout(1, 2048), chip=chip
    )
    expected_csa_kv = (
        2.0 * (512.0 + 64.0) * FP8_BYTES * 2048.0
        + 3.0 * _CSA2_IDX_BYTES * 2048.0
        + 4.0 * 128.0 * _CSA2_SWA_BYTES
    )
    assert csa_kv_bd.kv == pytest.approx(expected_csa_kv)

    # QSA 1024 B main + 128 B compressed keys + fixed state page bytes.
    qsa_geom = _base_qsa_geometry()
    qsa_per_tok = kv_bytes_per_token_per_layer(
        qsa_geom, fp8_dtypes, rf.Parallel(tp=8), "gqa", physical=True, chip=chip
    )
    assert qsa_per_tok == pytest.approx(_QSA_TOTAL_BYTES)
    qsa_bd = rf.hbm_breakdown_per_core_bytes(
        qsa_geom,
        fp8_dtypes,
        rf.Parallel(tp=8),
        rf.SeqKvLayout(1, 1024, physical_kv_layout=True),
        chip=chip,
    )
    assert qsa_bd.kv == pytest.approx(
        2.0 * 1024.0 * (_QSA_MAIN_BYTES + _QSA_COMP_K_BYTES)
    )
    qsa_tp1_bd = rf.hbm_breakdown_per_core_bytes(
        qsa_geom,
        fp8_dtypes,
        rf.Parallel(tp=1),
        rf.SeqKvLayout(1, 1024, physical_kv_layout=True),
        chip=chip,
    )
    # 2 KV heads sharded across TP8 keeps 1 KV head/rank (0.5x ring state vs TP1).
    qsa_tp1_ring = 2.0 * _QSA_FIXED_STATE_BYTES
    qsa_tp8_ring = _QSA_FIXED_STATE_BYTES
    assert qsa_bd.state >= qsa_tp8_ring
    assert (qsa_tp1_bd.state - qsa_tp1_ring) > 0.0
    assert (qsa_tp8_ring / qsa_tp1_ring) == pytest.approx(0.5)


def test_csa2_o_lora_param_and_tp4_hbm_conservation() -> None:
    """Verify CSA2 o_lora_rank and o_groups closed-form params and TP4 HBM weights."""
    chip = rf.CHIPS["tpu7x"]
    csa_geom = _base_csa2_geometry()
    csa_params = rf.param_counts(csa_geom)
    csa_unit_hbm = rf.hbm_breakdown_per_core_bytes(
        csa_geom, _UNIT_DTYPES, _UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert abs(csa_params.total_params - csa_unit_hbm.weights) <= _UNIT_BYTE_TOL
    csa_wq_a = csa_geom.hidden * csa_geom.q_lora_rank
    csa_wq_b_tp1 = csa_geom.q_lora_rank * csa_geom.num_heads * csa_geom.head_dim
    csa_wkv = csa_geom.hidden * csa_geom.head_dim
    o_lora = 256
    o_groups = 4
    n_idx_layers = 3
    csa_wo_a_tp1 = csa_geom.num_heads * csa_geom.head_dim * o_lora
    csa_wo_b_tp1 = o_groups * o_lora * csa_geom.hidden
    csa_idx = (
        csa_geom.q_lora_rank * csa_geom.index_n_heads * csa_geom.index_head_dim
        + csa_geom.hidden * csa_geom.index_head_dim
        + csa_geom.hidden * csa_geom.index_n_heads
    )
    expected_csa_attn_tp1 = float(
        csa_geom.num_layers
        * (csa_wq_a + csa_wq_b_tp1 + csa_wkv + csa_wo_a_tp1 + csa_wo_b_tp1)
        + n_idx_layers * csa_idx
    )
    assert csa_params.attention == pytest.approx(expected_csa_attn_tp1)

    tp4_par = rf.Parallel(tp=4, moe="tp_slice")
    nq_tp4 = csa_geom.num_heads // tp4_par.tp
    expected_csa_attn_tp4 = float(
        csa_geom.num_layers
        * (
            csa_wq_a
            + csa_geom.q_lora_rank * nq_tp4 * csa_geom.head_dim
            + csa_wkv
            + nq_tp4 * csa_geom.head_dim * o_lora
            + (o_groups * o_lora * csa_geom.hidden) / tp4_par.tp
        )
        + n_idx_layers * csa_idx
    )
    expected_csa_ffn_tp4 = float(
        csa_geom.num_layers
        * (
            (
                csa_geom.num_experts
                * csa_geom.ffn_num_matrices
                * csa_geom.hidden
                * csa_geom.moe_inter
                + csa_geom.ffn_num_matrices * csa_geom.hidden * csa_geom.shared_inter
            )
            / tp4_par.tp
            + csa_geom.hidden * csa_geom.num_experts
        )
    )
    expected_csa_head_tp4 = float(2 * csa_geom.vocab * csa_geom.hidden) / float(
        tp4_par.tp
    )
    csa_tp4_hbm = rf.hbm_breakdown_per_core_bytes(
        csa_geom, _UNIT_DTYPES, tp4_par, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert memory.compute_w_attn(
        csa_geom, _UNIT_DTYPES, tp4_par, rf.count_layer_types(csa_geom)
    ) == pytest.approx(expected_csa_attn_tp4)
    assert csa_tp4_hbm.weights == pytest.approx(
        expected_csa_attn_tp4 + expected_csa_ffn_tp4 + expected_csa_head_tp4
    )


def _engram_host_table_pair() -> tuple[rf.HostTableSpec, rf.HostTableSpec]:
    """Return paired dp_local host-table specs for residency and PCIe tests."""
    table_l0 = rf.HostTableSpec(
        name="engram_l0",
        layer_ids=(0,),
        elem_count=_HOST_TABLE_L0_ELEMS,
        scale_ratio=_UE8M0_SCALE_RATIO,
        table_dtype_role="w_dense",
        dense_proj_dtype_role="w_dense",
        default_hbm_resident=False,
        shard_axis="dp_local",
        h2d_bytes_per_tok=_HOST_TABLE_H2D_PER_LAYER,
        dense_proj_params=_HOST_TABLE_PROJ_ELEMS,
    )
    table_l2 = rf.HostTableSpec(
        name="engram_l2",
        layer_ids=(2,),
        elem_count=_HOST_TABLE_L1_ELEMS,
        scale_ratio=_UE8M0_SCALE_RATIO,
        table_dtype_role="w_dense",
        dense_proj_dtype_role="w_dense",
        default_hbm_resident=False,
        shard_axis="dp_local",
        h2d_bytes_per_tok=_HOST_TABLE_H2D_PER_LAYER,
        state_bytes_per_req=_HOST_TABLE_STATE_BYTES,
        dense_proj_params=_HOST_TABLE_PROJ_ELEMS,
    )
    return table_l0, table_l2


@pytest.mark.parametrize(
    ("mode", "expected_offloaded"),
    [
        ("hbm", 0.0),
        ("host", float(_HOST_TABLE_L0_ELEMS + _HOST_TABLE_L1_ELEMS)),
        ("auto", float(_HOST_TABLE_L0_ELEMS + _HOST_TABLE_L1_ELEMS)),
        ("first", float(_HOST_TABLE_L1_ELEMS)),
    ],
)
def test_host_table_unit_residency_conservation(
    mode: rf.HostTableResidency,
    expected_offloaded: float,
) -> None:
    """Verify HostTableSpec yields exact 1.0 B/elem conservation across modes."""
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    chip = rf.CHIPS["tpu7x"]
    params = rf.param_counts(geom)
    expected_host_params = float(
        _HOST_TABLE_L0_ELEMS + _HOST_TABLE_L1_ELEMS + 2 * _HOST_TABLE_PROJ_ELEMS
    )
    assert params.host_tables == pytest.approx(expected_host_params)
    offloaded = rf.offloaded_host_table_params(geom, mode)
    assert offloaded == pytest.approx(expected_offloaded)
    hbm = rf.hbm_breakdown_per_core_bytes(
        geom,
        _UNIT_DTYPES,
        _UNIT_PARALLEL,
        rf.SeqKvLayout(0, 0, host_table_residency=mode),
        chip=chip,
    )
    assert abs((params.total_params - offloaded) - hbm.weights) <= _UNIT_BYTE_TOL


def test_host_table_real_dtype_sharding_and_state() -> None:
    """Verify scale_ratio and dp_local host-core sharding apply under FP8."""
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES)
    par_dp8 = rf.Parallel(tp=1, dp=8)
    hbm_first = rf.hbm_breakdown_per_core_bytes(
        geom,
        fp8_dtypes,
        par_dp8,
        rf.SeqKvLayout(1, 0, host_table_residency="first"),
        chip=chip,
    )
    hbm_host = rf.hbm_breakdown_per_core_bytes(
        geom,
        fp8_dtypes,
        par_dp8,
        rf.SeqKvLayout(1, 0, host_table_residency="host"),
        chip=chip,
    )
    expected_l0_per_core = (
        float(_HOST_TABLE_L0_ELEMS) * (FP8_BYTES + _UE8M0_SCALE_RATIO) / 8.0
    )
    assert (hbm_first.weights - hbm_host.weights) == pytest.approx(expected_l0_per_core)
    assert hbm_host.state == pytest.approx(_HOST_TABLE_STATE_BYTES)


def test_host_table_offloaded_pcie_h2d_bounds() -> None:
    """Verify offloaded PCIe H2D is chip-scoped and never inflates hard_floor_s."""
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES)
    par_dp8 = rf.Parallel(tp=1, dp=8)
    shape_host = rf.StepShape(
        batch=16, rows_per_seq=1, context=1024, host_table_residency="host"
    )
    shape_hbm = rf.StepShape(
        batch=16, rows_per_seq=1, context=1024, host_table_residency="hbm"
    )
    opts = rf.FloorOptions(dtypes=fp8_dtypes)
    floor_host = rf.step_floor(geom, chip, par_dp8, shape_host, opts)
    floor_hbm = rf.step_floor(geom, chip, par_dp8, shape_hbm, opts)
    expected_pcie_s = (
        float(16 * chip.cores_per_chip)
        * (2.0 * _HOST_TABLE_H2D_PER_LAYER)
        / chip.pcie_bw
    )
    assert floor_host.pcie_s == pytest.approx(expected_pcie_s)
    assert floor_hbm.pcie_s == 0.0
    assert floor_host.hard_floor_s <= floor_hbm.hard_floor_s
    assert floor_host.hard_floor_s <= floor_host.envelope_floor_s
    assert floor_host.envelope_floor_s <= floor_host.serial_estimate_s
    # Dropping PCIe BW 100x makes offload PCIe-bound across hard, envelope, and serial.
    slow_pcie_chip = replace(chip, pcie_bw=chip.pcie_bw / 100.0)
    floor_slow = rf.step_floor(geom, slow_pcie_chip, par_dp8, shape_host, opts)
    assert floor_slow.hard_floor_s >= floor_slow.pcie_s
    assert floor_slow.hard_floor_s > floor_host.hard_floor_s
    assert floor_slow.hard_floor_s <= floor_slow.envelope_floor_s
    assert floor_slow.envelope_floor_s <= floor_slow.serial_estimate_s
    assert floor_slow.serial_estimate_s > floor_host.serial_estimate_s


def test_draft_spec_pp_last_stage_and_verify_cost() -> None:
    """Verify DraftSpec weights, KV dtype/offload skip, single-row verify, and PP."""
    draft_dspark = rf.DraftSpec(
        kind="dspark",
        num_layers=5,
        layer_kind="sliding_attention",
        dense_inter=2048,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=5,
        fc_replicated=False,
        markov_rank=256,
        draft_kv_dtype="fp8",
        skip_draft_kv_on_offload=True,
        single_row_lm_head_verify=True,
    )
    geom_single_row = replace(_base_msa_geometry(), draft=draft_dspark)
    geom_multi_row = replace(
        geom_single_row, draft=replace(draft_dspark, single_row_lm_head_verify=False)
    )
    chip = rf.CHIPS["tpu7x"]

    # Parameter conservation with dspark shared fc + markov head.
    params = rf.param_counts(geom_single_row)
    unit_hbm = rf.hbm_breakdown_per_core_bytes(
        geom_single_row, _UNIT_DTYPES, _UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert abs(params.total_params - unit_hbm.weights) <= _UNIT_BYTE_TOL
    expected_fc = 5.0 * 1024.0 * 1024.0
    expected_markov = 2.0 * 32000.0 * 256.0
    assert params.mtp > expected_fc + expected_markov

    # Separate draft_kv_dtype="fp8" keeps active draft SWA KV in on-chip HBM on offload,
    # while include_mtp_kv=False omits draft KV (U-32).
    int4_dt = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    par_tp8 = rf.Parallel(tp=8, kv_split=1)
    bd_with_draft_kv = rf.hbm_breakdown_per_core_bytes(
        geom_single_row,
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048, include_mtp_kv=True, kv_offload_enabled=False),
        chip=chip,
    )
    bd_with_offload_flag = rf.hbm_breakdown_per_core_bytes(
        geom_single_row,
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048, include_mtp_kv=True, kv_offload_enabled=True),
        chip=chip,
    )
    assert bd_with_draft_kv.kv == pytest.approx(bd_with_offload_flag.kv)
    bd_no_mtp_kv = rf.hbm_breakdown_per_core_bytes(
        geom_single_row,
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048, include_mtp_kv=False),
        chip=chip,
    )
    bd_no_draft = rf.hbm_breakdown_per_core_bytes(
        replace(geom_single_row, draft=None),
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048),
        chip=chip,
    )
    assert bd_no_mtp_kv.kv == pytest.approx(bd_no_draft.kv)
    expected_draft_kv = 5.0 * 2048.0 * (2.0 * 1.0 * 128.0 * FP8_BYTES)
    assert (bd_with_draft_kv.kv - bd_no_draft.kv) == pytest.approx(expected_draft_kv)

    # single_row_lm_head_verify reduces verify lm_head FLOPs by (spec_k + 1)x.
    spec = rf.SpecShape(batch=4, context=2048, spec_k=7)
    opts = rf.FloorOptions(dtypes=int4_dt)
    fl_single = rf.spec_cycle_floor(geom_single_row, chip, par_tp8, spec, opts)
    fl_multi = rf.spec_cycle_floor(geom_multi_row, chip, par_tp8, spec, opts)
    lm_single = next(mod for mod in fl_single.modules if mod.name == "lm_head")
    lm_multi = next(mod for mod in fl_multi.modules if mod.name == "lm_head")
    assert lm_multi.bf16_flops == pytest.approx(8.0 * lm_single.bf16_flops)

    # PP stage slicing keeps DraftSpec strictly on the last stage (end == num_layers).
    stage0 = stage_slice_geometry(geom_single_row, 0, 2)
    stage1 = stage_slice_geometry(geom_single_row, 2, 4)
    assert stage0.draft is None
    assert stage1.draft == draft_dspark
    part, peak_bd, last_total, feasible = rf.pp_stage_breakdowns(
        geom_single_row,
        _UNIT_DTYPES,
        rf.Parallel(tp=1, pp=2),
        workload=(0, 0),
        chip=chip,
    )
    assert feasible
    assert sum(part) == geom_single_row.num_layers
    assert last_total == pytest.approx(peak_bd.total)


def test_hf_loader_mxfp8_ue8m0_int4_kv_and_large_ignore_lists(
    tmp_path: Path,
) -> None:
    """Verify MXFP8, FP8+UE8M0+FP4, int4_per_token_head, and ignore-list parsing."""
    mxfp8_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
            "kv_cache_dtype": "int4_per_token_head",
            "ignored_layers": ["lm_head", "model.layers.3.block_sparse_moe.gate"],
        },
    }
    mxfp8_dt = rf.dtypes_from_hf_config(mxfp8_cfg)
    assert mxfp8_dt.w_dense == pytest.approx(_MXFP8_EXPECTED)
    assert mxfp8_dt.w_dense_dtype == "mxfp8"
    assert mxfp8_dt.w_expert == pytest.approx(NVFP4_BYTES)
    assert mxfp8_dt.w_expert_dtype == "nvfp4"
    assert mxfp8_dt.kv == pytest.approx(FP4_BYTES)
    assert mxfp8_dt.kv_dtype == rf.INT4_PER_TOKEN_HEAD_KV_DTYPE

    ue8m0_cfg: dict[str, object] = {
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    ue8m0_dt = rf.dtypes_from_hf_config(ue8m0_cfg)
    assert ue8m0_dt.w_dense == pytest.approx(_UE8M0_32X32_EXPECTED)
    assert ue8m0_dt.w_expert == pytest.approx(MXFP4_BYTES)

    ue8m0_128_cfg: dict[str, object] = {
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0",
        },
    }
    ue8m0_128_dt = rf.dtypes_from_hf_config(ue8m0_128_cfg)
    assert ue8m0_128_dt.w_dense == pytest.approx(_UE8M0_128X128_EXPECTED)

    large_ignore_list = [
        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
        for layer_idx in range(48)
    ] + [
        f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_qkv"
        for layer_idx in range(36)
    ]
    large_ignore_cfg: dict[str, object] = {
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            "modules_to_not_convert": ["lm_head", *large_ignore_list],
        },
    }
    large_ignore_dt = rf.dtypes_from_hf_config(large_ignore_cfg)
    assert large_ignore_dt.w_dense == pytest.approx(BF16_BYTES)
    assert large_ignore_dt.w_expert == pytest.approx(FP8_BYTES + 4.0 / (128.0 * 128.0))

    draft_json = tmp_path / "draft.json"
    draft_payload = {"num_hidden_layers": 5, "dspark_block_size": 7}
    draft_json.write_text(json.dumps(draft_payload), encoding="utf-8")
    assert rf.load_draft_hf_config(None) is None
    assert rf.load_draft_hf_config(draft_json) == draft_payload


def test_ced_prefill_replay_window_floor_soundness_and_pp_conservation() -> None:
    """Verify CED replay window lowers long-prefill floor and slices cleanly on PP."""
    geom = _base_csa2_geometry()
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=rf.MXFP8_BYTES, w_expert=MXFP4_BYTES)
    par = rf.Parallel(tp=8, moe="ep", ep=8)
    opts = rf.FloorOptions(dtypes=dtypes)

    # Pure decode is unaffected by execution="ced".
    dec_full = rf.step_floor(
        geom, chip, par, rf.StepShape(batch=4, context=2048, execution="full"), opts
    )
    dec_ced = rf.step_floor(
        geom, chip, par, rf.StepShape(batch=4, context=2048, execution="ced"), opts
    )
    assert dec_ced.hard_floor_s == pytest.approx(dec_full.hard_floor_s)

    # Prefill longer than sliding_window reduces compute/HBM on layers >= ced_boundary.
    pre_full = rf.step_floor(
        geom,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192, execution="full"),
        opts,
    )
    pre_ced = rf.step_floor(
        geom,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"),
        opts,
    )
    assert 0.0 < pre_ced.hard_floor_s < pre_full.hard_floor_s
    assert pre_ced.serial_estimate_s < pre_full.serial_estimate_s

    # PP2 split at boundary puts replay-only layers on stage 1.
    stage0 = stage_slice_geometry(geom, 0, 2)
    stage1 = stage_slice_geometry(geom, 2, 4)
    assert stage0.sparse_attn is not None
    assert stage1.sparse_attn is not None
    assert stage0.sparse_attn.ced_post_only is False
    assert stage1.sparse_attn.ced_post_only is True
    sf_stage0 = rf.step_floor(
        stage0,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"),
        opts,
    )
    sf_stage1 = rf.step_floor(
        stage1,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"),
        opts,
    )
    assert sf_stage1.matmul_bound_s < sf_stage0.matmul_bound_s

    # CED split merges same-named modules once so zero_weights strips w_full once.
    ced_prefill_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"
    )
    ced_mods = rf.pass_costs(geom, par, ced_prefill_shape, dtypes, chip=chip)
    ced_names = [mod.name for mod in ced_mods]
    assert len(ced_names) == len(set(ced_names))
    hbm_s, _, _, _ = rf.unpadded_strict_resource_buckets(
        geom,
        chip,
        par,
        ced_prefill_shape,
        rf.UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True),
    )
    replay_toks = geom.sliding_window
    pre_kv = (
        float(8192) * float(geom.head_dim + geom.qk_rope_head_dim) * FP8_BYTES
        + 2.0 * float(8192) * _CSA2_SWA_BYTES
        + float(8192) * _CSA2_IDX_BYTES
    )
    post_kv = (
        float(replay_toks) * float(geom.head_dim + geom.qk_rope_head_dim) * FP8_BYTES
        + 2.0 * float(replay_toks) * _CSA2_SWA_BYTES
    )
    assert hbm_s == pytest.approx((pre_kv + post_kv) / chip.hbm_bw)


def test_pp_ced_unpadded_prefill_filters_stage_boundary_modules() -> None:
    """PP>1 CED unpadded prefill keeps embed on stage 0 and lm_head on last stage."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    large_vocab = 131_072
    ced_window = 1024
    geom = replace(
        _base_csa2_geometry(),
        sliding_window=ced_window,
        vocab=large_vocab,
    )
    par_pp2 = rf.Parallel(tp=2, pp=2, ranks_per_chip=chip.cores_per_chip)
    scen = rf.TrafficScenario(
        name="pp2-ced-bound-le-est",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        execution="ced",
    )
    solve_ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    bound_in = _context_to_bound_input(solve_ctx, topo, par_pp2)
    hbm_b, mm_b, vec_b, link_b, pcie_b = _eval_unpadded_prefill_buckets_with_pcie(
        bound_in,
        par_pp2,
        topo,
        zero_weights=True,
    )
    coll_b = rf.eval_link_subset_bound_s(link_b, chip, topo)
    bound_res_s = max(hbm_b, mm_b, vec_b, coll_b, pcie_b)
    est_sf = rf.step_floor(
        geom,
        chip,
        par_pp2,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=scen.isl, execution="ced"),
        step.FloorOptions(dtypes=dtypes, topology=topo),
    )
    assert bound_res_s <= est_sf.serial_estimate_s

    plan = rf.solve_serving_plan(
        geom,
        dtypes,
        chip,
        scen,
        rf.SolveOptions(mode="mixed", topologies=(topo,)),
    )
    pp_cands = [pt for pt in plan.candidates if pt.decode_pool.pp > 1]
    assert pp_cands
    for pt in pp_cands:
        assert pt.bound_ttft_ms <= pt.envelope_ttft_ms
        assert pt.envelope_ttft_ms <= pt.est_ttft_ms


def test_pp_stage_slice_conservation_for_sparse_host_tables_and_draft() -> None:
    """Verify PP stage slicing rebases IDs and conserves weights, KV, and state."""
    table_l0 = rf.HostTableSpec(
        name="t0",
        layer_ids=(0,),
        elem_count=4_000_000,
        default_hbm_resident=False,
        shard_axis="tp",
        state_bytes_per_req=4096.0,
    )
    table_l3 = rf.HostTableSpec(
        name="t3",
        layer_ids=(3,),
        elem_count=6_000_000,
        default_hbm_resident=False,
        shard_axis="tp",
        state_bytes_per_req=8192.0,
    )
    draft = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        num_experts=16,
        top_k=2,
        moe_inter=512,
        fc_in_mult=2,
    )
    geom = replace(_base_csa2_geometry(), host_tables=(table_l0, table_l3), draft=draft)
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)

    s0 = stage_slice_geometry(geom, 0, 2)
    s1 = stage_slice_geometry(geom, 2, 4)
    assert [tbl.layer_ids for tbl in s0.host_tables] == [(0,)]
    assert [tbl.layer_ids for tbl in s1.host_tables] == [(1,)]
    assert s0.sparse_attn is not None
    assert s1.sparse_attn is not None
    assert s0.sparse_attn.kv_source_layer_ids == (1,)
    assert s1.sparse_attn.kv_source_layer_ids == (1,)
    assert s0.sparse_attn.index_source_layer_ids == (1,)
    assert s1.sparse_attn.index_source_layer_ids == (0, 1)
    assert s0.draft is None
    assert s1.draft == draft

    head_bytes = float(2 * geom.vocab * geom.hidden) * dtypes.lm_head / float(par.tp)
    for mode in ("auto", "hbm", "host", "first"):
        layout = rf.SeqKvLayout(2, 1024, host_table_residency=mode)
        full_bd = rf.hbm_breakdown_per_core_bytes(geom, dtypes, par, layout, chip=chip)
        bd0 = rf.hbm_breakdown_per_core_bytes(s0, dtypes, par, layout, chip=chip)
        bd1 = rf.hbm_breakdown_per_core_bytes(s1, dtypes, par, layout, chip=chip)
        # Each sliced stage carries full embed+lm_head once; subtract one extra copy.
        assert (bd0.weights + bd1.weights - head_bytes) == pytest.approx(
            full_bd.weights
        )
        assert (bd0.kv + bd1.kv) == pytest.approx(full_bd.kv)
        assert (bd0.state + bd1.state) == pytest.approx(full_bd.state)


def test_cli_execution_and_draft_flags_fail_closed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --execution ced, --host-table-residency, and --prefill-draft fail."""
    cfg_path = _FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    qwen_geom = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    parser = cli.build_parser()
    for bad_flag, bad_val, match_txt in (
        ("--execution", "ced", "CED"),
        ("--host-table-residency", "first", "host_tables"),
        ("--prefill-draft", None, "draft"),
    ):
        cli_args = [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "8",
            bad_flag,
        ]
        if bad_val is not None:
            cli_args.append(bad_val)
        parsed = parser.parse_args(cli_args)
        with pytest.raises(ValueError, match=match_txt):
            cli.validate_cli_geometry_flags(parsed, qwen_geom)
        assert cli.main(cli_args) == cli.EXIT_ERROR
        assert match_txt in capsys.readouterr().err

    # --kv-dtype preserves DraftSpec.draft_kv_dtype; --draft-kv-dtype overrides it.
    draft_geom = replace(
        qwen_geom,
        draft=rf.DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            draft_kv_dtype="fp8",
        ),
    )
    kv_args = parser.parse_args(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "8",
            "--kv-dtype",
            "bf16",
        ]
    )
    resolved_geom = cli.validate_cli_geometry_flags(kv_args, draft_geom)
    assert resolved_geom.draft is not None
    assert resolved_geom.draft.draft_kv_dtype == "fp8"
    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    dt_kv_only = cli.resolve_dtypes_from_args(kv_args, qwen_cfg, geometry=resolved_geom)
    assert modules.draft_kv_dtypes(resolved_geom, dt_kv_only).kv_dtype == "fp8"
    draft_kv_args = parser.parse_args(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "8",
            "--kv-dtype",
            "int4_per_token_head",
            "--draft-kv-dtype",
            "bf16",
        ]
    )
    validated_draft_geom = cli.validate_cli_geometry_flags(draft_kv_args, draft_geom)
    dt_draft_override = cli.resolve_dtypes_from_args(
        draft_kv_args, qwen_cfg, geometry=validated_draft_geom
    )
    assert modules.draft_kv_dtypes(resolved_geom, dt_draft_override).kv_dtype == "bf16"


def test_emit_provenance_records_all_four_new_cli_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify execution, residency, prefill-draft, and draft CLI provenance."""
    cfg_path = _FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    draft_path = tmp_path / "draft_cfg.json"
    draft_path.write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "dspark_block_size": 5,
                "dspark_use_dense_ffn": True,
                "dspark_ffn_hidden_size": 4096,
                "dspark_target_layer_ids": [10, 30, 50],
                "layer_types": ["sliding_attention", "sliding_attention"],
                "sliding_window": 4096,
            }
        ),
        encoding="utf-8",
    )
    base_args = [
        "solve",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "8",
        "--concurrency",
        "1",
        "--json",
    ]
    assert cli.main(base_args) == 0
    base_payload = json.loads(capsys.readouterr().out)
    override_args = [
        *base_args[:-1],
        "--draft-config",
        str(draft_path),
        "--kv-offload-gb",
        "64",
        "--prefill-draft",
        "--json",
    ]
    assert cli.main(override_args) == 0
    ov_payload = json.loads(capsys.readouterr().out)
    supplied = {
        entry["flag"]: entry for entry in ov_payload["provenance"]["supplied_values"]
    }
    assert supplied["--draft-config"]["value"] == str(draft_path)
    expected_offload_gb = 64.0
    assert supplied["--kv-offload-gb"]["value"] == pytest.approx(expected_offload_gb)
    assert supplied["--prefill-draft"]["value"] is True
    assert ov_payload["recommended"] != base_payload["recommended"]

    # Record --execution=ced and --host-table-residency=first on a CED+host geometry.
    ced_host_geom = replace(
        _base_csa2_geometry(),
        host_tables=(
            rf.HostTableSpec(
                name="tbl",
                layer_ids=(0,),
                elem_count=_HOST_TABLE_L0_ELEMS,
            ),
        ),
        draft=rf.DraftSpec(kind="dspark", num_layers=1, layer_kind="full_attention"),
    )
    ced_scen = replace(
        rf.build_example_scenario("chat-8k1k"),
        concurrencies=(1,),
        execution="ced",
        host_table_residency="first",
        prefill_draft=True,
    )
    ced_plan = rf.solve_serving_plan(
        ced_host_geom,
        rf.Dtypes(),
        rf.CHIPS["tpu7x"],
        ced_scen,
        rf.SolveOptions(mode="mixed", max_chips=4, draft_config_source=str(draft_path)),
    )
    ced_payload = emit.build_solve_payload(
        ced_plan, chip=rf.CHIPS["tpu7x"], dtypes=rf.Dtypes(), model="synthetic_ced"
    )
    ced_supplied = {
        entry["flag"]: entry for entry in ced_payload["provenance"]["supplied_values"]
    }
    assert ced_supplied["--execution"]["value"] == "ced"
    assert ced_supplied["--host-table-residency"]["value"] == "first"
    assert ced_supplied["--prefill-draft"]["value"] is True
    assert ced_supplied["--draft-config"]["value"] == str(draft_path)


def test_model_lockin_supports_optional_draft_fixture_and_digest(
    tmp_path: Path,
) -> None:
    """Verify manifest lock-in enforces optional draft_fixture SHA-256."""
    base_manifest = json.loads(
        (_FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    for entry in base_manifest["checkpoints"]:
        src = _FIXTURES_DIR / entry["fixture"]
        (tmp_path / entry["fixture"]).write_bytes(src.read_bytes())
        existing_draft = entry.get("draft_fixture")
        if existing_draft is not None:
            draft_src = _FIXTURES_DIR / existing_draft
            (tmp_path / existing_draft).write_bytes(draft_src.read_bytes())
    draft_bytes = json.dumps(
        {
            "num_hidden_layers": 2,
            "dspark_block_size": 5,
            "dspark_use_dense_ffn": True,
            "dspark_ffn_hidden_size": 4096,
            "dspark_target_layer_ids": [10, 30],
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": 4096,
        }
    ).encode("utf-8")
    draft_name = "qwen3_5_397b_fp8_dspark.json"
    (tmp_path / draft_name).write_bytes(draft_bytes)
    draft_digest = base64.b64encode(hashlib.sha256(draft_bytes).digest()).decode(
        "ascii"
    )
    base_manifest["checkpoints"][0]["draft_fixture"] = draft_name
    base_manifest["checkpoints"][0]["draft_sha256_b64"] = draft_digest
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")

    test_model_lockin.verify_model_manifest(manifest_path, tmp_path)

    # Corrupting the draft digest must fail lock-in verification.
    base_manifest["checkpoints"][0]["draft_sha256_b64"] = "bad_digest=="
    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
    with pytest.raises(AssertionError):
        test_model_lockin.verify_model_manifest(manifest_path, tmp_path)


def test_one_based_ple_layer_ids_conversion_and_validation() -> None:
    """Verify 1-based HF ple_layer_ids converts to 0-based indices cleanly."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    text_cfg = dict(base_cfg["text_config"])
    text_cfg["ple_layer_ids"] = [2]
    cfg_valid = {**base_cfg, "text_config": text_cfg}
    geom = rf.from_hf_config(cfg_valid)
    assert geom.ple_layer_ids == (1,)

    for bad_ids in ([0], [61]):
        bad_text = dict(base_cfg["text_config"])
        bad_text["ple_layer_ids"] = bad_ids
        with pytest.raises(ValueError, match="ple_layer_ids"):
            rf.from_hf_config({**base_cfg, "text_config": bad_text})


def test_legacy_mtp_strips_target_host_tables_and_sparse_attn() -> None:
    """Verify legacy MTP (draft=None) drops target host_tables and sparse_attn."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    parallel = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    host_tbl = rf.HostTableSpec(
        name="target_tbl",
        layer_ids=(0, 2),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=_TP_SHARDED_HOST_H2D_BYTES,
        dense_proj_params=_HOST_TABLE_PROJ_ELEMS,
    )
    mtp_geom = replace(
        _base_qsa_geometry(),
        mtp_layers=1,
        mtp_inter=512,
        host_tables=(host_tbl,),
        draft=None,
    )
    clean_geom = replace(mtp_geom, host_tables=())
    opts = rf.FloorOptions(dtypes=dtypes)

    target_only = rf.step_floor(
        mtp_geom,
        chip,
        parallel,
        rf.StepShape(
            batch=4, rows_per_seq=3, context=2048, host_table_residency="host"
        ),
        opts,
    )
    spec_floor = rf.spec_cycle_floor(
        mtp_geom,
        chip,
        parallel,
        rf.SpecShape(batch=4, context=2048, spec_k=2, host_table_residency="host"),
        opts,
    )
    host_mods = [
        mod for mod in spec_floor.modules if mod.name == f"host_table_{host_tbl.name}"
    ]
    assert len(host_mods) == 1
    assert spec_floor.pcie_s == pytest.approx(target_only.pcie_s)

    # Draft attention in legacy MTP uses plain GQA without QSA keys or indexer.
    draft_gqa = next(mod for mod in spec_floor.modules if mod.name == "draft_gqa")
    expected_draft_gqa = next(
        mod
        for mod in rf.step_floor(
            replace(
                clean_geom,
                num_layers=1,
                layer_types=("full_attention",),
                sparse_attn=None,
                mtp_layers=0,
            ),
            chip,
            parallel,
            rf.StepShape(batch=4, rows_per_seq=1, context=2048),
            opts,
        ).modules
        if mod.name == "gqa"
    )
    assert draft_gqa.hbm_bytes == pytest.approx(2.0 * expected_draft_gqa.hbm_bytes)
    assert draft_gqa.fp8_flops == pytest.approx(2.0 * expected_draft_gqa.fp8_flops)


def test_multilayer_host_table_first_residency_pp_conservation() -> None:
    """Verify multi-layer HostTableSpec under first residency avoids double scaling."""
    chip = rf.CHIPS["tpu7x"]
    table_two_layers = rf.HostTableSpec(
        name="shared_tbl",
        layer_ids=(0, 2),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=65_536.0,
        resident_on_first=None,
    )
    base_geom = replace(_base_msa_geometry(), host_tables=())
    tbl_geom = replace(base_geom, host_tables=(table_two_layers,))
    par_pp2 = rf.Parallel(tp=1, pp=2)
    pp_opts = rf.PpStageOptions(host_table_residency="first")

    base_part, base_peak, base_last, base_ok = rf.pp_stage_breakdowns(
        base_geom, _UNIT_DTYPES, par_pp2, workload=(0, 0), options=pp_opts, chip=chip
    )
    tbl_part, tbl_peak, tbl_last, tbl_ok = rf.pp_stage_breakdowns(
        tbl_geom, _UNIT_DTYPES, par_pp2, workload=(0, 0), options=pp_opts, chip=chip
    )
    assert base_ok
    assert tbl_ok
    assert base_part == (2, 2)
    assert tbl_part == (2, 2)
    half_table_bytes = float(_TP_SHARDED_HOST_ELEMS) * 0.5
    assert (tbl_peak.weights - base_peak.weights) == pytest.approx(half_table_bytes)
    assert tbl_last == pytest.approx(base_last)

    # Uniform pp=2 HBM breakdown keeps exact 1/2 table bytes on stage 0 (not 1/4).
    base_bd = rf.hbm_breakdown_per_core_bytes(
        base_geom,
        _UNIT_DTYPES,
        par_pp2,
        rf.SeqKvLayout(0, 0, host_table_residency="first"),
        chip=chip,
    )
    tbl_bd = rf.hbm_breakdown_per_core_bytes(
        tbl_geom,
        _UNIT_DTYPES,
        par_pp2,
        rf.SeqKvLayout(0, 0, host_table_residency="first"),
        chip=chip,
    )
    assert (tbl_bd.weights - base_bd.weights) == pytest.approx(half_table_bytes)

    # Uniform pp=2 step path matches PCIe-bound stage 1 on tpu7x and HBM-bound stage 0
    # when PCIe does not bottleneck stage 1.
    step_shape = rf.StepShape(batch=4, context=128, host_table_residency="first")
    unif_mods = rf.pass_costs(tbl_geom, par_pp2, step_shape, _UNIT_DTYPES, chip=chip)
    stage0_mods = rf.pass_costs(
        stage_slice_geometry(tbl_geom, 0, 2),
        rf.Parallel(tp=1, pp=1),
        step_shape,
        _UNIT_DTYPES,
        chip=chip,
    )
    stage1_mods = rf.pass_costs(
        stage_slice_geometry(tbl_geom, 2, tbl_geom.num_layers),
        rf.Parallel(tp=1, pp=1),
        step_shape,
        _UNIT_DTYPES,
        chip=chip,
    )
    unif_tbl = next(m for m in unif_mods if m.name == "host_table_shared_tbl")
    stage0_tbl = next(m for m in stage0_mods if m.name == "host_table_shared_tbl")
    stage1_tbl = next(m for m in stage1_mods if m.name == "host_table_shared_tbl")
    assert stage0_tbl.pcie_h2d_s == 0.0
    assert stage1_tbl.pcie_h2d_s > 0.0
    assert unif_tbl.pcie_h2d_s == pytest.approx(stage1_tbl.pcie_h2d_s)
    assert unif_tbl.hbm_bytes == pytest.approx(stage1_tbl.hbm_bytes)

    fast_pcie_bw = 1.0e18
    fast_unif_mods = rf.pass_costs(
        tbl_geom,
        par_pp2,
        step_shape,
        _UNIT_DTYPES,
        chip=replace(chip, pcie_bw=fast_pcie_bw),
    )
    fast_unif_tbl = next(m for m in fast_unif_mods if m.name == "host_table_shared_tbl")
    assert fast_unif_tbl.hbm_bytes == pytest.approx(stage0_tbl.hbm_bytes)


def _hybrid_qsa_geometry() -> rf.ModelGeometry:
    """Build a 4-layer hybrid GDN + QSA geometry with sparse sources on layers 2-3."""
    base_qsa = _base_qsa_geometry()
    assert base_qsa.sparse_attn is not None
    return replace(
        base_qsa,
        layer_types=(
            "linear_attention",
            "linear_attention",
            "indexed_attention",
            "indexed_attention",
        ),
        sparse_attn=replace(
            base_qsa.sparse_attn,
            kv_source_layer_ids=(2, 3),
            index_source_layer_ids=(2, 3),
        ),
    )


def _qsa_only_geometry() -> rf.ModelGeometry:
    """Build a 2-layer indexed-attention-only QSA geometry."""
    base_qsa = _base_qsa_geometry()
    assert base_qsa.sparse_attn is not None
    return replace(
        base_qsa,
        layer_types=("indexed_attention",) * 2,
        num_layers=2,
        sparse_attn=replace(
            base_qsa.sparse_attn,
            kv_source_layer_ids=(0, 1),
            index_source_layer_ids=(0, 1),
        ),
    )


def test_hybrid_qsa_pp_stage_slice_conservation() -> None:
    """Verify PP stage slicing conserves weights, KV, and QSA state."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    hybrid_qsa = _hybrid_qsa_geometry()
    stage0 = stage_slice_geometry(hybrid_qsa, 0, 2)
    stage1 = stage_slice_geometry(hybrid_qsa, 2, 4)
    head_bytes = (
        float(2 * hybrid_qsa.vocab * hybrid_qsa.hidden)
        * fp8_dtypes.lm_head
        / float(par.tp)
    )
    layout = rf.SeqKvLayout(2, 1024, physical_kv_layout=True)
    full_bd = rf.hbm_breakdown_per_core_bytes(
        hybrid_qsa, fp8_dtypes, par, layout, chip=chip
    )
    bd0 = rf.hbm_breakdown_per_core_bytes(stage0, fp8_dtypes, par, layout, chip=chip)
    bd1 = rf.hbm_breakdown_per_core_bytes(stage1, fp8_dtypes, par, layout, chip=chip)
    assert (bd0.weights + bd1.weights - head_bytes) == pytest.approx(full_bd.weights)
    assert (bd0.kv + bd1.kv) == pytest.approx(full_bd.kv)
    assert (bd0.state + bd1.state) == pytest.approx(full_bd.state)


def test_empty_sparse_source_ids_fallback_to_dense_kv() -> None:
    """Verify empty sparse source IDs do not add extra KV or state."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    hybrid_qsa = _hybrid_qsa_geometry()
    assert hybrid_qsa.sparse_attn is not None
    layout = rf.SeqKvLayout(2, 1024, physical_kv_layout=True)
    empty_qsa_src = replace(
        hybrid_qsa,
        layer_types=("full_attention",) * 4,
        sparse_attn=replace(
            hybrid_qsa.sparse_attn,
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
        ),
    )
    plain_gqa = replace(empty_qsa_src, sparse_attn=None)
    assert rf.hbm_breakdown_per_core_bytes(
        empty_qsa_src, fp8_dtypes, par, layout, chip=chip
    ) == pytest.approx(
        rf.hbm_breakdown_per_core_bytes(plain_gqa, fp8_dtypes, par, layout, chip=chip)
    )
    assert kv_bytes_per_token_per_layer(
        empty_qsa_src, fp8_dtypes, par, "gqa", physical=True, chip=chip
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(
            plain_gqa, fp8_dtypes, par, "gqa", physical=True, chip=chip
        )
    )

    base_msa = _base_msa_geometry()
    assert base_msa.sparse_attn is not None
    empty_msa_src = replace(
        base_msa,
        sparse_attn=replace(
            base_msa.sparse_attn,
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
        ),
    )
    assert kv_bytes_per_token_per_layer(
        empty_msa_src, fp8_dtypes, par, "gqa", physical=True, chip=chip
    ) == pytest.approx(float(2 * (4 // par.tp) * 128) * FP8_BYTES)
    msa_floor = rf.step_floor(
        empty_msa_src,
        chip,
        par,
        rf.StepShape(batch=2, context=32_768),
        rf.FloorOptions(dtypes=fp8_dtypes),
    )
    plain_msa_floor = rf.step_floor(
        replace(empty_msa_src, sparse_attn=None, layer_types=("gqa",) * 4),
        chip,
        par,
        rf.StepShape(batch=2, context=32_768),
        rf.FloorOptions(dtypes=fp8_dtypes),
    )
    msa_gqa = next(module for module in msa_floor.modules if module.name == "gqa")
    plain_gqa_mod = next(
        module for module in plain_msa_floor.modules if module.name == "gqa"
    )
    assert msa_gqa.fp8_flops == pytest.approx(plain_gqa_mod.fp8_flops)
    assert msa_gqa.hbm_bytes == pytest.approx(plain_gqa_mod.hbm_bytes)
    assert msa_gqa.hbm_bytes_min == pytest.approx(plain_gqa_mod.hbm_bytes_min)
    assert msa_gqa.bf16_flops == pytest.approx(plain_gqa_mod.bf16_flops)


def test_qsa_fixed_state_bytes_scale_with_kv_dtype() -> None:
    """Verify QSA fixed_state_page_bytes scales linearly with dtypes.kv."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    bf16_kv_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=BF16_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    qsa_only = _qsa_only_geometry()
    bd_tp1_fp8 = rf.hbm_breakdown_per_core_bytes(
        qsa_only, fp8_dtypes, rf.Parallel(tp=1), rf.SeqKvLayout(2, 0), chip=chip
    )
    bd_fp8 = rf.hbm_breakdown_per_core_bytes(
        qsa_only, fp8_dtypes, par, rf.SeqKvLayout(2, 0), chip=chip
    )
    bd_bf16 = rf.hbm_breakdown_per_core_bytes(
        qsa_only, bf16_kv_dtypes, par, rf.SeqKvLayout(2, 0), chip=chip
    )
    assert bd_tp1_fp8.state == pytest.approx(2.0 * 2.0 * _QSA_FIXED_STATE_BYTES)
    # Two KV heads sharded across TP=2 halve per-rank QSA ring state.
    assert bd_fp8.state == pytest.approx(0.5 * bd_tp1_fp8.state)
    assert bd_bf16.state == pytest.approx(2.0 * bd_fp8.state)


def test_qsa_decode_kv_read_under_int4_per_token_head() -> None:
    """Verify QSA decode KV read under int4_per_token_head matches main + extra."""
    chip = rf.CHIPS["tpu7x"]
    int4_kv_dtypes = rf.Dtypes(
        w_dense=FP8_BYTES,
        w_expert=MXFP4_BYTES,
        kv=FP4_BYTES,
        kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE,
    )
    qsa_only = _qsa_only_geometry()
    qsa_i4_par = rf.Parallel(tp=2, moe="ep", ep=2)
    qsa_i4_floor = rf.step_floor(
        qsa_only,
        chip,
        qsa_i4_par,
        rf.StepShape(batch=2, context=1024),
        rf.FloorOptions(dtypes=int4_kv_dtypes),
    )
    qsa_i4_zero = rf.step_floor(
        qsa_only,
        chip,
        qsa_i4_par,
        rf.StepShape(batch=0, rows_per_seq=0, context=0),
        rf.FloorOptions(dtypes=int4_kv_dtypes),
    )
    qsa_i4_gqa = next(mod for mod in qsa_i4_floor.modules if mod.name == "gqa")
    qsa_i4_gqa0 = next(mod for mod in qsa_i4_zero.modules if mod.name == "gqa")
    kv_heads_rank = qsa_only.num_kv_heads // 2
    expected_i4_main_per_tok = (
        float(2 * qsa_only.head_dim * kv_heads_rank) * FP4_BYTES
        + float(kv_heads_rank) * _INT4_PTH_SCALE_BYTES_PER_HEAD
    )
    expected_qsa_i4_kv = 2.0 * float(2 * 1024) * expected_i4_main_per_tok
    assert (qsa_i4_gqa.hbm_bytes_min - qsa_i4_gqa0.hbm_bytes_min) == pytest.approx(
        expected_qsa_i4_kv
    )
    assert kv_bytes_per_token_per_layer(
        qsa_only, int4_kv_dtypes, rf.Parallel(tp=2), "gqa", physical=True, chip=chip
    ) == pytest.approx(expected_i4_main_per_tok + _QSA_COMP_K_BYTES)


def test_partial_frequency_msa_pp_conservation() -> None:
    """Verify partial-frequency MSA conserves KV, step HBM, and scores across PP."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    partial_msa = replace(
        _base_msa_geometry(),
        sparse_attn=replace(
            _base_msa_geometry().sparse_attn,
            kv_source_layer_ids=(2, 3),
            index_source_layer_ids=(2, 3),
        ),
    )
    p_s0 = stage_slice_geometry(partial_msa, 0, 2)
    p_s1 = stage_slice_geometry(partial_msa, 2, 4)
    p_layout = rf.SeqKvLayout(4, 32_768, physical_kv_layout=True)
    p_full_bd = rf.hbm_breakdown_per_core_bytes(
        partial_msa, fp8_dt, par, p_layout, chip=chip
    )
    p_s0_bd = rf.hbm_breakdown_per_core_bytes(p_s0, fp8_dt, par, p_layout, chip=chip)
    p_s1_bd = rf.hbm_breakdown_per_core_bytes(p_s1, fp8_dt, par, p_layout, chip=chip)
    assert (p_s0_bd.kv + p_s1_bd.kv) == pytest.approx(p_full_bd.kv)
    for test_shape in (
        rf.StepShape(batch=2, context=32_768),
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8_192),
    ):
        opts = rf.FloorOptions(dtypes=fp8_dt)
        f_full = next(
            m
            for m in rf.step_floor(partial_msa, chip, par, test_shape, opts).modules
            if m.name == "gqa"
        )
        f_s0 = next(
            m
            for m in rf.step_floor(p_s0, chip, par, test_shape, opts).modules
            if m.name == "gqa"
        )
        f_s1 = next(
            m
            for m in rf.step_floor(p_s1, chip, par, test_shape, opts).modules
            if m.name == "gqa"
        )
        plain_s0 = replace(p_s0, sparse_attn=None, layer_types=("gqa",) * 2)
        f_plain = next(
            m
            for m in rf.step_floor(plain_s0, chip, par, test_shape, opts).modules
            if m.name == "gqa"
        )
        assert f_s0.hbm_bytes == pytest.approx(f_plain.hbm_bytes)
        assert f_s0.bf16_flops == pytest.approx(f_plain.bf16_flops)
        assert (f_s0.hbm_bytes + f_s1.hbm_bytes) == pytest.approx(f_full.hbm_bytes)
        assert (f_s0.bf16_flops + f_s1.bf16_flops) == pytest.approx(f_full.bf16_flops)


def test_csa2_ignores_compress_ratios_in_decode_kv_read() -> None:
    """Verify CSA2 decode KV reads do not apply compress_ratios attenuation."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, moe="ep", ep=2)
    shape = rf.StepShape(batch=4, rows_per_seq=1, context=1024)
    opts = rf.FloorOptions(dtypes=dtypes)

    csa_no_ratio = replace(_base_csa2_geometry(), compress_ratios=())
    csa_with_ratio = replace(
        csa_no_ratio, compress_ratios=(_CSA2_COMPRESS_RATIO,) * csa_no_ratio.num_layers
    )
    floor_no_ratio = rf.step_floor(csa_no_ratio, chip, par, shape, opts)
    floor_with_ratio = rf.step_floor(csa_with_ratio, chip, par, shape, opts)
    mla_no_ratio = next(mod for mod in floor_no_ratio.modules if mod.name == "mla")
    mla_with_ratio = next(mod for mod in floor_with_ratio.modules if mod.name == "mla")
    assert mla_with_ratio.hbm_bytes == pytest.approx(mla_no_ratio.hbm_bytes)
    assert mla_with_ratio.hbm_bytes_min == pytest.approx(mla_no_ratio.hbm_bytes_min)


def test_dspark_markov_flop_weight_and_zero_weight_scaling() -> None:
    """Verify dspark Markov FLOP/weight scaling and zero-weight stripping."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=BF16_BYTES, lm_head=BF16_BYTES
    )
    parallel_tp2 = rf.Parallel(tp=2, moe="ep", ep=2)
    dspark_markov = rf.DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="sliding_attention",
        dense_inter=512,
        sliding_window=128,
        block_size=_MARKOV_SPEC_K,
        fc_in_mult=2,
        markov_rank=_MARKOV_RANK,
    )
    geom_dspark = replace(_base_msa_geometry(), draft=dspark_markov)
    spec = rf.SpecShape(batch=4, context=1024, spec_k=_MARKOV_SPEC_K)
    opts = rf.FloorOptions(dtypes=dtypes)

    floor_k7 = rf.spec_cycle_floor(geom_dspark, chip, parallel_tp2, spec, opts)
    floor_k1 = rf.spec_cycle_floor(
        geom_dspark, chip, parallel_tp2, replace(spec, spec_k=1), opts
    )
    markov_k7 = next(
        module for module in floor_k7.modules if module.name == "draft_markov"
    )
    markov_k1 = next(
        module for module in floor_k1.modules if module.name == "draft_markov"
    )
    expected_elems = float(2 * geom_dspark.vocab * _MARKOV_RANK // parallel_tp2.tp)
    assert markov_k7.hbm_bytes == pytest.approx(expected_elems * BF16_BYTES)
    assert markov_k7.bf16_flops == pytest.approx(
        float(_MARKOV_SPEC_K) * markov_k1.bf16_flops
    )

    step_shape = rf.StepShape(batch=4, rows_per_seq=1, context=1024)
    buckets_with_weights = rf.unpadded_strict_resource_buckets(
        geom_dspark,
        chip,
        parallel_tp2,
        step_shape,
        rf.UnpaddedFloorOptions(
            dtypes=dtypes, spec_k=_MARKOV_SPEC_K, zero_weights=False
        ),
    )
    buckets_zero_weights = rf.unpadded_strict_resource_buckets(
        geom_dspark,
        chip,
        parallel_tp2,
        step_shape,
        rf.UnpaddedFloorOptions(
            dtypes=dtypes, spec_k=_MARKOV_SPEC_K, zero_weights=True
        ),
    )
    assert buckets_zero_weights[0] < buckets_with_weights[0]
    assert buckets_zero_weights[1] == pytest.approx(buckets_with_weights[1])


def test_tp_sharded_host_table_hbm_and_pcie_scaling() -> None:
    """Verify TP-sharded host-table HBM lookup and PCIe H2D both scale as 1/tp."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=BF16_BYTES, lm_head=BF16_BYTES
    )
    parallel_tp2 = rf.Parallel(tp=2, moe="ep", ep=2)
    parallel_tp4 = rf.Parallel(tp=4, moe="ep", ep=4)
    opts = rf.FloorOptions(dtypes=dtypes)
    tp_table = rf.HostTableSpec(
        name="tp_tbl",
        layer_ids=(0,),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=_TP_SHARDED_HOST_H2D_BYTES,
    )
    geom_tp_table = replace(_base_msa_geometry(), host_tables=(tp_table,))
    floor_tp2_host = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp2,
        rf.StepShape(batch=8, context=1024, host_table_residency="host"),
        opts,
    )
    floor_tp4_host = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp4,
        rf.StepShape(batch=8, context=1024, host_table_residency="host"),
        opts,
    )
    expected_tp2_pcie = (
        float(8 * chip.cores_per_chip)
        * (_TP_SHARDED_HOST_H2D_BYTES / 2.0)
        / chip.pcie_bw
    )
    assert floor_tp2_host.pcie_s == pytest.approx(expected_tp2_pcie)
    assert floor_tp2_host.pcie_s == pytest.approx(2.0 * floor_tp4_host.pcie_s)

    floor_tp2_hbm = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp2,
        rf.StepShape(batch=8, context=1024, host_table_residency="hbm"),
        opts,
    )
    floor_tp4_hbm = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp4,
        rf.StepShape(batch=8, context=1024, host_table_residency="hbm"),
        opts,
    )
    mod_tp2_hbm = next(
        module
        for module in floor_tp2_hbm.modules
        if module.name == f"host_table_{tp_table.name}"
    )
    mod_tp4_hbm = next(
        module
        for module in floor_tp4_hbm.modules
        if module.name == f"host_table_{tp_table.name}"
    )
    assert mod_tp2_hbm.hbm_bytes == pytest.approx(
        8.0 * (_TP_SHARDED_HOST_H2D_BYTES / 2.0)
    )
    assert mod_tp2_hbm.hbm_bytes == pytest.approx(2.0 * mod_tp4_hbm.hbm_bytes)


def test_empty_layer_ids_host_table_pp_conservation() -> None:
    """Verify HostTableSpec(layer_ids=()) conserves table weights across PP stages."""
    chip = rf.CHIPS["tpu7x"]
    global_tbl = rf.HostTableSpec(
        name="global_tbl",
        layer_ids=(),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
    )
    base_geom = replace(_base_msa_geometry(), host_tables=())
    tbl_geom = replace(base_geom, host_tables=(global_tbl,))
    par_pp1 = rf.Parallel(tp=1, pp=1)
    par_pp2 = rf.Parallel(tp=1, pp=2)
    head_bytes = float(2 * tbl_geom.vocab * tbl_geom.hidden) * _UNIT_DTYPES.lm_head

    s0 = stage_slice_geometry(tbl_geom, 0, 2)
    s1 = stage_slice_geometry(tbl_geom, 2, 4)
    assert s0.host_tables[0].elem_count + s1.host_tables[0].elem_count == (
        _TP_SHARDED_HOST_ELEMS
    )

    for mode, expected_peak_tbl in (
        ("auto", 0.0),
        ("host", 0.0),
        ("hbm", 0.5 * float(_TP_SHARDED_HOST_ELEMS)),
        ("first", float(_TP_SHARDED_HOST_ELEMS) / float(tbl_geom.num_layers)),
    ):
        layout = rf.SeqKvLayout(0, 0, host_table_residency=mode)
        full_bd = rf.hbm_breakdown_per_core_bytes(
            tbl_geom, _UNIT_DTYPES, par_pp1, layout, chip=chip
        )
        bd0 = rf.hbm_breakdown_per_core_bytes(
            s0, _UNIT_DTYPES, par_pp1, layout, chip=chip
        )
        bd1 = rf.hbm_breakdown_per_core_bytes(
            s1, _UNIT_DTYPES, par_pp1, layout, chip=chip
        )
        assert (bd0.weights + bd1.weights - head_bytes) == pytest.approx(
            full_bd.weights
        )
        _, base_peak, _, _ = rf.pp_stage_breakdowns(
            base_geom,
            _UNIT_DTYPES,
            par_pp2,
            workload=(0, 0),
            options=rf.PpStageOptions(host_table_residency=mode),
            chip=chip,
        )
        part, peak, last_tot, ok = rf.pp_stage_breakdowns(
            tbl_geom,
            _UNIT_DTYPES,
            par_pp2,
            workload=(0, 0),
            options=rf.PpStageOptions(host_table_residency=mode),
            chip=chip,
        )
        assert ok
        expected_part = (2, 2)
        assert part == expected_part
        assert (peak.weights - base_peak.weights) == pytest.approx(expected_peak_tbl)
        assert (peak.weights + last_tot) == pytest.approx(full_bd.weights)


def test_qsa_dcp_tp_span_kv_scaling() -> None:
    """Verify TP-spanning DCP on QSA keeps per-rank KV at 1/8 (not 1/64) of total."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dt = rf.Dtypes(kv=FP8_BYTES, kv_dtype="fp8")
    qsa_8h = replace(
        _base_qsa_geometry(),
        num_layers=2,
        layer_types=("indexed_attention", "indexed_attention"),
        num_kv_heads=8,
        head_dim=128,
        sparse_attn=rf.SparseAttnSpec(
            kind="qsa",
            kv_source_layer_ids=(0, 1),
            index_source_layer_ids=(),
            dcp_span="tp",
        ),
    )
    tp1_par = rf.Parallel(tp=1, kv_split=1)
    tp8_par = rf.Parallel(tp=8, kv_split=8)
    bd_tp1 = rf.hbm_breakdown_per_core_bytes(
        qsa_8h, fp8_dt, tp1_par, rf.SeqKvLayout(1, 1024), chip=chip
    )
    bd_tp8 = rf.hbm_breakdown_per_core_bytes(
        qsa_8h, fp8_dt, tp8_par, rf.SeqKvLayout(1, 1024), chip=chip
    )
    dcp_factor = 8.0
    assert bd_tp8.kv == pytest.approx(bd_tp1.kv / dcp_factor)
    lin_tp1, _ = memory.kv_bytes_per_core_parts(
        qsa_8h, fp8_dt, tp1_par, 1024, physical=True, chip=chip
    )
    lin_tp8, _ = memory.kv_bytes_per_core_parts(
        qsa_8h, fp8_dt, tp8_par, 1024, physical=True, chip=chip
    )
    assert lin_tp8 == pytest.approx(lin_tp1 / dcp_factor)


def test_steady_state_batch_cap_accounts_for_draft_swa_kv() -> None:
    """Verify steady-state batch cap shrinks when draft has sliding_window > 0."""
    chip = rf.CHIPS["tpu7x"]
    draft_swa = rf.DraftSpec(
        kind="dspark",
        num_layers=4,
        layer_kind="sliding_attention",
        dense_inter=512,
        sliding_window=1024,
        skip_draft_kv_on_offload=True,
    )
    geom = replace(
        _base_msa_geometry(),
        sliding_window=0,
        layer_types=("gqa",) * 4,
        sparse_attn=None,
        draft=draft_swa,
    )
    assert geom.sliding_window == 0
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    hbm_limit_b = 45 * (1 << 20)
    small_chip = replace(chip, hbm_bytes=hbm_limit_b)
    target_tp = 8
    target_concurrency = 64
    base_scen = replace(
        rf.build_example_scenario("chat-8k1k"),
        isl=4096,
        osl=512,
        prefix_hit_rate=0.95,
        accept_len=2.0,
        concurrencies=(1, 16, target_concurrency),
        think_time_s=None,
    )
    solve_opts = rf.SolveOptions(
        mode="mixed",
        max_chips=target_tp,
        hbm_reserve_gb=0.0,
        topologies=(rf.TOPOLOGIES["2x2x1"],),
    )
    geom_no_draft = replace(geom, draft=None)
    plan_no_draft = rf.solve_serving_plan(
        geom_no_draft,
        dtypes,
        small_chip,
        replace(base_scen, accept_len=1.0),
        solve_opts,
    )
    plan_with_draft_kv = rf.solve_serving_plan(
        geom, dtypes, small_chip, base_scen, solve_opts
    )
    plan_tiny_offload = rf.solve_serving_plan(
        geom, dtypes, small_chip, replace(base_scen, kv_offload_gb=1e-6), solve_opts
    )
    pts_no_draft = [
        point
        for point in plan_no_draft.candidates
        if point.decode_pool.tp == target_tp
        and point.decode_pool.pp == 1
        and point.concurrency == target_concurrency
        and point.decode_pool.resident_batch_cap is not None
        and point.kv_cache_capacity_tokens is not None
    ]
    pts_with = [
        point
        for point in plan_with_draft_kv.candidates
        if point.decode_pool.tp == target_tp
        and point.decode_pool.pp == 1
        and point.concurrency == target_concurrency
        and point.decode_pool.resident_batch_cap is not None
        and point.kv_cache_capacity_tokens is not None
    ]
    pts_tiny_offload = [
        point
        for point in plan_tiny_offload.candidates
        if point.decode_pool.tp == target_tp
        and point.decode_pool.pp == 1
        and point.concurrency == target_concurrency
        and point.decode_pool.resident_batch_cap is not None
        and point.kv_cache_capacity_tokens is not None
    ]
    assert pts_no_draft
    assert pts_with
    assert pts_tiny_offload
    max_cap_no_draft = max(
        point.decode_pool.resident_batch_cap
        for point in pts_no_draft
        if point.decode_pool.resident_batch_cap is not None
    )
    max_cap_with = max(
        point.decode_pool.resident_batch_cap
        for point in pts_with
        if point.decode_pool.resident_batch_cap is not None
    )
    max_cap_tiny_offload = max(
        point.decode_pool.resident_batch_cap
        for point in pts_tiny_offload
        if point.decode_pool.resident_batch_cap is not None
    )
    # Draft SWA KV shrinks steady-state batch cap and remains in HBM under tiny offload.
    assert 0 < max_cap_with < max_cap_no_draft
    assert max_cap_tiny_offload == max_cap_with
    max_tok_with = max(
        point.kv_cache_capacity_tokens
        for point in pts_with
        if point.kv_cache_capacity_tokens is not None
    )
    max_tok_tiny_offload = max(
        point.kv_cache_capacity_tokens
        for point in pts_tiny_offload
        if point.kv_cache_capacity_tokens is not None
    )
    assert max_tok_with <= max_tok_tiny_offload <= max_tok_with + 64
    assert max(p.floor_throughput_per_chip for p in pts_with) == pytest.approx(
        max(p.floor_throughput_per_chip for p in pts_tiny_offload)
    )


def test_unpadded_strict_buckets_include_prefill_draft() -> None:
    """Verify prefill_draft=True raises unpadded buckets with and without weights."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    geom = replace(
        _base_msa_geometry(),
        draft=rf.DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            dense_inter=512,
            sliding_window=128,
            block_size=3,
            fc_in_mult=2,
        ),
    )
    shape_off = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=1024, prefill_draft=False
    )
    shape_on = replace(shape_off, prefill_draft=True)
    for zero_w in (False, True):
        opts = rf.UnpaddedFloorOptions(dtypes=dtypes, zero_weights=zero_w)
        b_off = rf.unpadded_strict_resource_buckets(geom, chip, par, shape_off, opts)
        b_on = rf.unpadded_strict_resource_buckets(geom, chip, par, shape_on, opts)
        assert b_on[0] > b_off[0]
        assert b_on[1] > b_off[1]


@pytest.mark.parametrize(
    ("block_size", "num_layers", "accept_len", "expected_k"),
    [
        (7, 3, 2.5, 7),
        (1, 5, 2.5, 5),
        (3, 2, 5.2, 5),
    ],
)
def test_resolve_spec_k_with_draft_spec(
    block_size: int,
    num_layers: int,
    accept_len: float,
    expected_k: int,
) -> None:
    """Verify resolve_spec_k picks max(block_size, num_layers, ceil(accept_len)-1)."""
    draft = rf.DraftSpec(
        kind="dspark",
        num_layers=num_layers,
        layer_kind="full_attention",
        block_size=block_size,
    )
    geom = replace(_base_msa_geometry(), draft=draft)
    scen = replace(
        rf.build_example_scenario("chat-8k1k"),
        accept_len=accept_len,
        spec_tokens=None,
    )
    assert schema.resolve_spec_k(geom, scen) == expected_k


def _dense_dspark_draft_config() -> dict[str, object]:
    """Build a dense-FFN DSpark draft HF config for variant parsing checks."""
    return {
        "num_hidden_layers": 5,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "dspark_target_layer_ids": [10, 30, 50],
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 4096,
        "dspark_block_size": 7,
        "dspark_markov_rank": 128,
    }


def _expected_dense_dspark_spec() -> rf.DraftSpec:
    """Return expected DraftSpec matching _dense_dspark_draft_config."""
    return rf.DraftSpec(
        kind="dspark",
        num_layers=5,
        layer_kind="sliding_attention",
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=4096,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=3,
        fc_replicated=False,
        markov_rank=128,
        draft_kv_dtype="",
        skip_draft_kv_on_offload=False,
        single_row_lm_head_verify=False,
    )


@pytest.mark.parametrize(
    ("draft_config", "expected_spec"),
    [
        (_dense_dspark_draft_config(), _expected_dense_dspark_spec()),
        (
            {
                "num_hidden_layers": 3,
                "dspark_use_dense_ffn": False,
                "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 8,
                "dspark_target_layer_ids": [5, 15],
                "layer_types": ["full_attention"] * 3,
                "dspark_block_size": 4,
            },
            rf.DraftSpec(
                kind="dspark",
                num_layers=3,
                layer_kind="full_attention",
                num_experts=128,
                top_k=8,
                moe_inter=0,
                shared_inter=0,
                dense_inter=0,
                sliding_window=0,
                block_size=4,
                fc_in_mult=2,
                fc_replicated=False,
                markov_rank=0,
                draft_kv_dtype="",
                skip_draft_kv_on_offload=False,
                single_row_lm_head_verify=False,
            ),
        ),
        (
            {"text_config": _dense_dspark_draft_config()},
            _expected_dense_dspark_spec(),
        ),
        (
            {
                "dflash_config": {
                    "num_hidden_layers": 2,
                    "target_layer_ids": [1, 2, 3, 4],
                    "layer_types": ["swa", "swa"],
                    "sliding_window": 256,
                    "block_size": 6,
                }
            },
            rf.DraftSpec(
                kind="dspark",
                num_layers=2,
                layer_kind="swa",
                sliding_window=256,
                block_size=6,
                fc_in_mult=4,
            ),
        ),
    ],
)
def test_from_hf_config_draft_spec_variants(
    draft_config: dict[str, object],
    expected_spec: rf.DraftSpec,
) -> None:
    """Verify from_hf_config DraftSpec parsing across supported layouts."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    geom = rf.from_hf_config(base_cfg, draft_config=draft_config)
    assert geom.draft == expected_spec


@pytest.mark.parametrize(
    ("draft_config", "exc_type", "match_text"),
    [
        ({}, ValueError, "num_hidden_layers"),
        ({"num_hidden_layers": 0}, ValueError, "num_hidden_layers"),
        (
            {"num_hidden_layers": 2, "layer_types": ["unknown_attn"]},
            rf.UnsupportedArchitectureError,
            "Unknown draft",
        ),
        (
            {
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "sliding_attention"],
            },
            rf.UnsupportedArchitectureError,
            "Mixed layer_types",
        ),
    ],
)
def test_from_hf_config_draft_spec_fail_closed(
    draft_config: dict[str, object],
    exc_type: type[Exception],
    match_text: str,
) -> None:
    """Verify invalid draft configs raise explicit fail-closed errors."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    with pytest.raises(exc_type, match=match_text):
        rf.from_hf_config(base_cfg, draft_config=draft_config)


def test_qsa_prefill_index_key_write_continuity_across_budget() -> None:
    """Verify QSA prefill HBM writes compressed index keys smoothly across budget."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8)
    geom = replace(
        _base_qsa_geometry(),
        num_layers=2,
        layer_types=("indexed_attention", "indexed_attention"),
        sparse_attn=replace(
            _base_qsa_geometry().sparse_attn,
            kv_source_layer_ids=(0, 1),
            index_source_layer_ids=(0, 1),
        ),
    )
    budget = geom.qsa_budget

    def _gqa_hbm(prefill_tokens: int) -> float:
        """Return GQA module HBM bytes for one prefill token count."""
        mods = rf.pass_costs(
            geom,
            par,
            rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=prefill_tokens),
            dtypes,
            chip=chip,
        )
        return next(mod.hbm_bytes for mod in mods if mod.name == "gqa")

    h_below_0 = _gqa_hbm(budget - 1)
    h_at = _gqa_hbm(budget)
    h_above_1 = _gqa_hbm(budget + 1)
    marginal_below = h_at - h_below_0
    marginal_above = h_above_1 - h_at
    # Physical 128B row packing on 2 KV rows pads to 4 * 256B = _QSA_MAIN_BYTES (1024B).
    expected_marginal = 2.0 * (_QSA_MAIN_BYTES + _QSA_COMP_K_BYTES)
    assert marginal_below == pytest.approx(expected_marginal)
    assert marginal_above == pytest.approx(expected_marginal)


def test_crossover_propagates_ced_and_offload_flags() -> None:
    """Verify crossover propagates execution, residency, prefill_draft, offload."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    draft = rf.DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="sliding_attention",
        dense_inter=2048,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=2,
        fc_replicated=False,
        markov_rank=256,
        draft_kv_dtype="fp8",
        skip_draft_kv_on_offload=True,
        single_row_lm_head_verify=True,
    )
    csa2_geom = replace(_base_csa2_geometry(), draft=draft, sliding_window=1024)
    base_scen = rf.TrafficScenario(
        name="crossover-flags-full",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        execution="full",
        prefill_draft=False,
        kv_offload_gb=0.0,
    )
    ced_only_scen = replace(base_scen, name="crossover-flags-ced", execution="ced")
    draft_offload_scen = replace(
        base_scen,
        name="crossover-flags-draft-offload",
        accept_len=2.0,
        prefill_draft=True,
        kv_offload_gb=64.0,
    )
    plan = rf.solve_serving_plan(
        csa2_geom,
        dtypes,
        chip,
        base_scen,
        rf.SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    assert plan.candidates
    target = plan.candidates[0]
    pool = target.decode_pool
    pools_full, _ctx_full = rf_crossover.setup_crossover_sweep(
        csa2_geom, dtypes, chip, base_scen, (target,), topologies=(topo,)
    )
    pools_ced, ctx_ced = rf_crossover.setup_crossover_sweep(
        csa2_geom, dtypes, chip, ced_only_scen, (target,), topologies=(topo,)
    )
    pools_do, ctx_do = rf_crossover.setup_crossover_sweep(
        csa2_geom, dtypes, chip, draft_offload_scen, (target,), topologies=(topo,)
    )
    pools_do_no_spec, _ = rf_crossover.setup_crossover_sweep(
        csa2_geom,
        dtypes,
        chip,
        replace(draft_offload_scen, accept_len=1.0),
        (target,),
        topologies=(topo,),
    )
    # 1. execution="ced" must reduce prefill step duration relative to "full".
    pre_full_s = pools_full.mix_meta[0].bounds.sf_ttft.serial_estimate_s
    assert pools_ced.mix_meta[0].bounds.sf_ttft.serial_estimate_s < pre_full_s
    assert rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
        0.5, pools_ced, ctx_ced
    )

    # 2. prefill_draft=True adds draft prefill cost when spec_k > 0, else 0.
    assert pools_do.mix_meta[0].bounds.sf_ttft.serial_estimate_s > pre_full_s
    assert pools_do_no_spec.mix_meta[0].bounds.sf_ttft.serial_estimate_s == (
        pytest.approx(pre_full_s)
    )
    assert rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
        0.5, pools_do, ctx_do
    )

    # 3. Active draft SWA KV remains in HBM when offload > 0, while fixed and
    # linear offload skip draft KV when skip_draft_kv_on_offload is True (U-30/U-32).
    pool_par = rf.Parallel(
        tp=pool.tp,
        pp=pool.pp,
        pcp=pool.pcp,
        kv_split=pool.kv_split,
        ranks_per_chip=chip.cores_per_chip,
    )
    hbm_off = rf.hbm_breakdown_per_core_bytes(
        csa2_geom,
        dtypes,
        pool_par,
        rf.SeqKvLayout(1, 8192, include_mtp_kv=True, kv_offload_enabled=True),
        chip=chip,
    )
    hbm_on = rf.hbm_breakdown_per_core_bytes(
        csa2_geom,
        dtypes,
        pool_par,
        rf.SeqKvLayout(1, 8192, include_mtp_kv=True, kv_offload_enabled=False),
        chip=chip,
    )
    assert hbm_off.kv == pytest.approx(hbm_on.kv)
    _lin_off, fixed_off = rf.kv_bytes_per_core_parts(
        csa2_geom,
        dtypes,
        pool_par,
        8192,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=True,
    )
    _lin_on, fixed_on = rf.kv_bytes_per_core_parts(
        csa2_geom,
        dtypes,
        pool_par,
        8192,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=False,
    )
    assert fixed_off < fixed_on
    lin_draft_geom = replace(
        csa2_geom, draft=replace(draft, layer_kind="full_attention", sliding_window=0)
    )
    lin_off, _ = rf.kv_bytes_per_core_parts(
        lin_draft_geom,
        dtypes,
        pool_par,
        8192,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=True,
    )
    lin_on, _ = rf.kv_bytes_per_core_parts(
        lin_draft_geom,
        dtypes,
        pool_par,
        8192,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=False,
    )
    assert lin_off < lin_on
    lin_target = replace(target, decode_pool=replace(pool, kv_offload_gb=64.0))
    pools_lin_off, _ = rf_crossover.setup_crossover_sweep(
        lin_draft_geom,
        dtypes,
        chip,
        replace(draft_offload_scen, kv_offload_gb=64.0),
        (lin_target,),
        topologies=(topo,),
    )
    lin_noskip = replace(
        lin_draft_geom,
        draft=replace(
            draft,
            layer_kind="full_attention",
            sliding_window=0,
            skip_draft_kv_on_offload=False,
        ),
    )
    pools_lin_noskip, _ = rf_crossover.setup_crossover_sweep(
        lin_noskip,
        dtypes,
        chip,
        replace(draft_offload_scen, kv_offload_gb=64.0),
        (lin_target,),
        topologies=(topo,),
    )
    lin_off_scen = replace(draft_offload_scen, kv_offload_gb=64.0)
    lin_off_lookup = _KvPartsLookup(
        lin_draft_geom,
        dtypes,
        chip,
        _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True),
    )
    lin_noskip_lookup = _KvPartsLookup(
        lin_noskip,
        dtypes,
        chip,
        _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True),
    )
    lin_off_kv = _build_mixed_kv_geometry(
        pools_lin_off.mix_meta[0].point, lin_off_scen, chip, lin_off_lookup
    )
    lin_noskip_kv = _build_mixed_kv_geometry(
        pools_lin_noskip.mix_meta[0].point, lin_off_scen, chip, lin_noskip_lookup
    )
    assert lin_off_kv.pcie_slope < lin_noskip_kv.pcie_slope
    assert lin_off_kv.cap_ratio >= lin_noskip_kv.cap_ratio
    assert pools_lin_off.mix_meta[0].d_pool.kv_offload_gb == pytest.approx(64.0)
    do_lookup = _KvPartsLookup(
        csa2_geom,
        dtypes,
        chip,
        _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True),
    )
    do_kv = _build_mixed_kv_geometry(
        pools_do.mix_meta[0].point, draft_offload_scen, chip, do_lookup
    )
    assert do_kv.pcie_slope > 0.0


def test_int4_per_token_head_scale_scales_with_kv_heads_per_rank() -> None:
    """Verify 4-bit KV scale bytes scale linearly with KV heads on rank and MSA pads."""
    chip = rf.CHIPS["tpu7x"]
    msa_geom = _base_msa_geometry()
    int4_dtypes = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    fp8_dtypes = rf.Dtypes(kv=FP8_BYTES, kv_dtype="fp8")

    # 1 KV head/rank (tp=8, kv_split=1): 128 + 8 = 136 B main + 68 B idx = 204 B.
    b_h1 = kv_bytes_per_token_per_layer(
        msa_geom,
        int4_dtypes,
        rf.Parallel(tp=8, kv_split=1),
        "gqa",
        physical=True,
        chip=chip,
    )
    # 2 KV heads/rank (tp=8, kv_split=4): 256 + 16 = 272 B main + 68 B idx = 340 B.
    b_h2 = kv_bytes_per_token_per_layer(
        msa_geom,
        int4_dtypes,
        rf.Parallel(tp=8, kv_split=4),
        "gqa",
        physical=True,
        chip=chip,
    )
    # 4 KV heads/rank (tp=8, kv_split=8): 512 + 32 = 544 B main + 68 B idx = 612 B.
    b_h4 = kv_bytes_per_token_per_layer(
        msa_geom,
        int4_dtypes,
        rf.Parallel(tp=8, kv_split=8),
        "gqa",
        physical=True,
        chip=chip,
    )
    assert b_h1 == pytest.approx(204.0)
    assert b_h2 == pytest.approx(340.0)
    assert b_h4 == pytest.approx(612.0)

    # MSA FP8 physical=True pads 2 KV rows to 4 (512 B + 128 B index = 640 B),
    # while physical=False stays unpadded (256 B + 128 B = 384 B).
    fp8_phys = kv_bytes_per_token_per_layer(
        msa_geom,
        fp8_dtypes,
        rf.Parallel(tp=8, kv_split=1),
        "gqa",
        physical=True,
        chip=chip,
    )
    fp8_raw = kv_bytes_per_token_per_layer(
        msa_geom,
        fp8_dtypes,
        rf.Parallel(tp=8, kv_split=1),
        "gqa",
        physical=False,
        chip=chip,
    )
    assert fp8_raw == pytest.approx(384.0)
    assert fp8_phys == pytest.approx(640.0)


def test_pp_disjoint_single_layer_host_tables_do_not_stack() -> None:
    """Verify distinct single-layer host tables distribute cleanly across PP stages."""
    chip = rf.CHIPS["tpu7x"]
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES)
    par_pp2 = rf.Parallel(tp=1, pp=2)
    base_geom = replace(geom, host_tables=())
    stage0 = stage_slice_geometry(geom, 0, 2)
    stage1 = stage_slice_geometry(geom, 2, 4)
    base_s0 = stage_slice_geometry(base_geom, 0, 2)
    base_s1 = stage_slice_geometry(base_geom, 2, 4)

    for mode in ("hbm", "host"):
        layout = rf.SeqKvLayout(1, 0, host_table_residency=mode)
        bd_pp2 = rf.hbm_breakdown_per_core_bytes(
            geom, dtypes, par_pp2, layout, chip=chip
        )
        bd_base = rf.hbm_breakdown_per_core_bytes(
            base_geom, dtypes, par_pp2, layout, chip=chip
        )
        bd_s0 = rf.hbm_breakdown_per_core_bytes(
            stage0, dtypes, rf.Parallel(tp=1, pp=1), layout, chip=chip
        )
        bd_s1 = rf.hbm_breakdown_per_core_bytes(
            stage1, dtypes, rf.Parallel(tp=1, pp=1), layout, chip=chip
        )
        bd_b0 = rf.hbm_breakdown_per_core_bytes(
            base_s0, dtypes, rf.Parallel(tp=1, pp=1), layout, chip=chip
        )
        bd_b1 = rf.hbm_breakdown_per_core_bytes(
            base_s1, dtypes, rf.Parallel(tp=1, pp=1), layout, chip=chip
        )
        max_stage_tbl_w = max(
            bd_s0.weights - bd_b0.weights, bd_s1.weights - bd_b1.weights
        )
        assert (bd_pp2.weights - bd_base.weights) == pytest.approx(max_stage_tbl_w)

    # Mixed PP=2 step floor charges at most one host table on one stage, never both.
    step_host = rf.StepShape(
        batch=16, rows_per_seq=1, context=1024, host_table_residency="host"
    )
    opts = rf.FloorOptions(dtypes=dtypes)
    fl_pp2 = rf.step_floor(geom, chip, par_pp2, step_host, opts)
    single_table_pcie = (
        float(16 * chip.cores_per_chip) * _HOST_TABLE_H2D_PER_LAYER / chip.pcie_bw
    )
    assert fl_pp2.pcie_s == pytest.approx(single_table_pcie)
    assert fl_pp2.hard_floor_s >= fl_pp2.pcie_s

    # Solver admits PP=2 under host_table_residency='hbm' when 1 table fits HBM limit.
    part_s0 = stage_slice_geometry(geom, 0, 2)
    bd_s1_full = rf.hbm_breakdown_per_core_bytes(
        stage1,
        dtypes,
        rf.Parallel(tp=8, pp=1),
        rf.SeqKvLayout(1, 512, host_table_residency="hbm"),
        chip=chip,
    )
    bd_s0_full = rf.hbm_breakdown_per_core_bytes(
        part_s0,
        dtypes,
        rf.Parallel(tp=8, pp=1),
        rf.SeqKvLayout(1, 512, host_table_residency="hbm"),
        chip=chip,
    )
    peak_one_stage = max(bd_s0_full.total, bd_s1_full.total)
    tight_chip = replace(chip, hbm_bytes=int(peak_one_stage * 1.15))
    scen = replace(
        rf.build_example_scenario("chat-8k1k"),
        isl=256,
        osl=128,
        concurrencies=(1,),
        think_time_s=None,
        host_table_residency="hbm",
    )
    plan = rf.solve_serving_plan(
        geom,
        dtypes,
        tight_chip,
        scen,
        rf.SolveOptions(
            mode="mixed",
            max_chips=16,
            hbm_reserve_gb=0.0,
            topologies=(rf.TOPOLOGIES["2x2x4"],),
        ),
    )
    min_pp_degree = 2
    assert any(cand.decode_pool.pp >= min_pp_degree for cand in plan.candidates)


def test_qsa_draft_ring_state_scales_with_rank_kv_heads() -> None:
    """Verify target and draft QSA ring state both scale with kv_heads_on_rank."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    qsa_no_draft = replace(_qsa_only_geometry(), num_kv_heads=4)
    qsa_with_draft = replace(
        qsa_no_draft,
        draft=rf.DraftSpec(
            kind="mtp",
            num_layers=2,
            layer_kind="indexed_attention",
            dense_inter=512,
        ),
    )
    for tp_deg in (1, 2, 4):
        par = rf.Parallel(tp=tp_deg, pp=1)
        bd_no = rf.hbm_breakdown_per_core_bytes(
            qsa_no_draft,
            fp8_dt,
            par,
            rf.SeqKvLayout(2, 0, include_mtp_kv=True),
            chip=chip,
        )
        bd_no_spec = rf.hbm_breakdown_per_core_bytes(
            qsa_with_draft,
            fp8_dt,
            par,
            rf.SeqKvLayout(2, 0, include_mtp_kv=False),
            chip=chip,
        )
        bd_yes = rf.hbm_breakdown_per_core_bytes(
            qsa_with_draft,
            fp8_dt,
            par,
            rf.SeqKvLayout(2, 0, include_mtp_kv=True),
            chip=chip,
        )
        expected_target = float(2 * 2) * _QSA_FIXED_STATE_BYTES / float(tp_deg)
        expected_draft = float(2 * 2) * _QSA_FIXED_STATE_BYTES / float(tp_deg)
        assert bd_no.state == pytest.approx(expected_target)
        assert bd_no_spec.state == pytest.approx(expected_target)
        assert (bd_yes.state - bd_no.state) == pytest.approx(expected_draft)


def test_mla_and_dsa_int4_per_token_head_scales() -> None:
    """Verify MLA and DSA 4-bit per-token KV adds FP32 scale bytes matching steps."""
    chip = rf.CHIPS["tpu7x"]
    fp4_dt = rf.Dtypes(kv=FP4_BYTES, kv_dtype="fp4")
    int4_dt = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    par = rf.Parallel(tp=8, moe="ep", ep=8)

    dsa_geom = rf.ModelGeometry(
        hidden=1024,
        num_layers=2,
        layer_types=("dsa", "mla"),
        num_heads=16,
        num_kv_heads=1,
        head_dim=512,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        vocab=32000,
        mtp_layers=0,
        q_lora_rank=256,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=256,
        indexer_types=("full", ""),
    )
    mla_fp4_raw = kv_bytes_per_token_per_layer(
        dsa_geom, fp4_dt, par, "mla", physical=False, chip=chip
    )
    mla_int4_raw = kv_bytes_per_token_per_layer(
        dsa_geom, int4_dt, par, "mla", physical=False, chip=chip
    )
    assert (mla_int4_raw - mla_fp4_raw) == pytest.approx(FP32_BYTES)

    dsa_fp4_raw = kv_bytes_per_token_per_layer(
        dsa_geom, fp4_dt, par, "dsa", physical=False, chip=chip
    )
    dsa_int4_raw = kv_bytes_per_token_per_layer(
        dsa_geom, int4_dt, par, "dsa", physical=False, chip=chip
    )
    assert (dsa_int4_raw - dsa_fp4_raw) == pytest.approx(
        FP32_BYTES + INT4_INDEX_SCALE_BYTES
    )

    mla_fp4_phys = kv_bytes_per_token_per_layer(
        dsa_geom, fp4_dt, par, "mla", physical=True, chip=chip
    )
    mla_int4_phys = kv_bytes_per_token_per_layer(
        dsa_geom, int4_dt, par, "mla", physical=True, chip=chip
    )
    assert (mla_int4_phys - mla_fp4_phys) == pytest.approx(FP32_BYTES)

    # Step MLA/DSA KV read strict min bytes mirror logical FP32 scale delta.
    fl_fp4 = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=4, context=128),
        rf.FloorOptions(dtypes=fp4_dt),
    )
    fl_int4 = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=4, context=128),
        rf.FloorOptions(dtypes=int4_dt),
    )
    fl_fp4_z = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, context=0),
        rf.FloorOptions(dtypes=fp4_dt),
    )
    fl_int4_z = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, context=0),
        rf.FloorOptions(dtypes=int4_dt),
    )
    for mod_name in ("mla", "dsa"):
        read_fp4 = next(
            m.hbm_bytes_min for m in fl_fp4.modules if m.name == mod_name
        ) - next(m.hbm_bytes_min for m in fl_fp4_z.modules if m.name == mod_name)
        read_int4 = next(
            m.hbm_bytes_min for m in fl_int4.modules if m.name == mod_name
        ) - next(m.hbm_bytes_min for m in fl_int4_z.modules if m.name == mod_name)
        assert (read_int4 - read_fp4) == pytest.approx(4.0 * 128.0 * FP32_BYTES)

    # Above index_topk, DSA also reads 4-bit indexer keys with FP32 scale per token.
    fl_fp4_hi = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=4, context=512),
        rf.FloorOptions(dtypes=fp4_dt),
    )
    fl_int4_hi = rf.step_floor(
        dsa_geom,
        chip,
        par,
        rf.StepShape(batch=4, context=512),
        rf.FloorOptions(dtypes=int4_dt),
    )
    dsa_read_fp4_hi = next(
        m.hbm_bytes_min for m in fl_fp4_hi.modules if m.name == "dsa"
    ) - next(m.hbm_bytes_min for m in fl_fp4_z.modules if m.name == "dsa")
    dsa_read_int4_hi = next(
        m.hbm_bytes_min for m in fl_int4_hi.modules if m.name == "dsa"
    ) - next(m.hbm_bytes_min for m in fl_int4_z.modules if m.name == "dsa")
    assert (dsa_read_int4_hi - dsa_read_fp4_hi) == pytest.approx(
        4.0 * 256.0 * FP32_BYTES + 4.0 * 512.0 * INT4_INDEX_SCALE_BYTES
    )


def test_skip_draft_kv_on_offload_applies_to_host_prefix_only() -> None:
    """Verify skip_draft_kv_on_offload expands host prefix capacity, not active HBM."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, kv_split=1)
    draft_lin = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        dense_inter=512,
        skip_draft_kv_on_offload=True,
    )
    geom_skip = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=draft_lin,
    )
    geom_noskip = replace(
        geom_skip, draft=replace(draft_lin, skip_draft_kv_on_offload=False)
    )

    b_kv, fix_kv = memory.kv_bytes_per_core_parts(
        geom_skip,
        dtypes,
        par,
        4096,
        physical=False,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=False,
    )
    w_b = rf.hbm_footprint_per_core_bytes(
        geom_skip, dtypes, par, rf.SeqKvLayout(0, 0), chip=chip
    )
    offload_bytes = 64.0 * float(1 << 20)
    kv_fit = rf.KvFitInput(
        working_set_batch=16,
        ctx_full=4096,
        hbm_limit_b=w_b + 512.0 * float(1 << 20),
        w_base_b=w_b,
        b_kv_phys_core=b_kv,
        offload_b_per_core=offload_bytes,
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=fix_kv,
        include_mtp_kv=True,
    )
    cap_skip, _ = memory.kv_capacity_and_hit_rate(
        geom_skip, dtypes, par, 16, kv_fit, chip=chip
    )
    cap_noskip, _ = memory.kv_capacity_and_hit_rate(
        geom_noskip, dtypes, par, 16, kv_fit, chip=chip
    )
    assert cap_skip > cap_noskip


def test_draft_drops_mismatched_empirical_hull_and_clamps_active_experts() -> None:
    """Verify mismatched empirical hull drops on draft and active experts clamp."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    draft_small = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        num_experts=8,
        top_k=2,
        moe_inter=256,
        fc_in_mult=2,
    )
    geom = replace(_base_csa2_geometry(), draft=draft_small, sliding_window=0)
    hull_model = occupancy.ExpertActivationModel(
        regime="empirical_hull",
        decode_token_grid=(1, 4, 16),
        decode_active_experts=(16.0, 16.0, 16.0),
        prefill_token_grid=(16, 128),
        prefill_active_experts=(16.0, 16.0),
    )
    # Direct active_experts_envelope stays bounded by dispatched * experts_per_token.
    single_tok_dispatch = occupancy.ExpertDispatch(
        num_experts=128,
        experts_per_token=3,
        dispatched_tokens=1,
        ep_shards=1,
        is_prefill=False,
    )
    assert occupancy.active_experts_envelope(
        hull_model, single_tok_dispatch
    ) == pytest.approx(3.0)

    par = rf.Parallel(tp=2, moe="ep", ep=2)
    spec_shape = rf.SpecShape(batch=1, context=1024, spec_k=3)
    fl = rf.spec_cycle_floor(
        geom,
        chip,
        par,
        spec_shape,
        rf.FloorOptions(dtypes=dtypes, activation_model=hull_model),
    )
    assert fl.hard_floor_s <= fl.envelope_floor_s <= fl.serial_estimate_s
    draft_moe_mod = next(m for m in fl.modules if m.name == "draft_moe")
    assert draft_moe_mod.envelope_hbm_bytes <= draft_moe_mod.hbm_bytes

    pref_fl = rf.step_floor(
        geom,
        chip,
        par,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=16, prefill_draft=True),
        rf.FloorOptions(dtypes=dtypes, activation_model=hull_model),
    )
    assert pref_fl.hard_floor_s <= pref_fl.envelope_floor_s <= pref_fl.serial_estimate_s


def test_mixed_prefill_draft_and_post_ced_pp_handoff() -> None:
    """Verify mixed prefill_draft cost and post-CED clipped PP handoff tokens."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    draft = rf.DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="sliding_attention",
        dense_inter=1024,
        sliding_window=512,
        block_size=4,
    )
    geom = replace(_base_csa2_geometry(), draft=draft)
    scen_no_spec = rf.TrafficScenario(
        name="mixed-draft-no-spec",
        isl=2048,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
        prefill_draft=False,
    )
    scen_no_spec_draft = replace(
        scen_no_spec, name="mixed-draft-no-spec-on", prefill_draft=True
    )
    scen_off = replace(scen_no_spec, name="mixed-draft-off", accept_len=2.0)
    scen_on = replace(scen_off, name="mixed-draft-on", prefill_draft=True)
    opts = rf.SolveOptions(mode="mixed", max_chips=4, topologies=(topo,))
    plan_no_spec = rf.solve_serving_plan(geom, dtypes, chip, scen_no_spec, opts)
    plan_no_spec_draft = rf.solve_serving_plan(
        geom, dtypes, chip, scen_no_spec_draft, opts
    )
    plan_off = rf.solve_serving_plan(geom, dtypes, chip, scen_off, opts)
    plan_on = rf.solve_serving_plan(geom, dtypes, chip, scen_on, opts)
    assert plan_no_spec.recommended is not None
    assert plan_no_spec_draft.recommended is not None
    assert plan_no_spec_draft.recommended.est_ttft_ms == pytest.approx(
        plan_no_spec.recommended.est_ttft_ms
    )
    assert plan_off.recommended is not None
    assert plan_on.recommended is not None
    assert plan_on.recommended.est_ttft_ms > plan_off.recommended.est_ttft_ms

    # Post-CED PP stage handoff sends sliding_window tokens, not full prefill tokens.
    ced_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"
    )
    par_pp2 = rf.Parallel(tp=2, pp=2)
    pp_opts = rf.FloorOptions(dtypes=dtypes)
    fl_full_pp = scale_pp_stage_floor(
        geom,
        chip,
        par_pp2,
        (replace(ced_shape, execution="full"), pp_opts),
        (2, 2),
        reduce="sum",
    )
    fl_ced_pp = scale_pp_stage_floor(
        geom, chip, par_pp2, (ced_shape, pp_opts), (2, 2), reduce="sum"
    )
    assert fl_ced_pp.serial_estimate_s < fl_full_pp.serial_estimate_s
    post_ced_geom = stage_slice_geometry(geom, 2, 4)
    stage1_ced = scale_pp_stage_floor(
        post_ced_geom,
        chip,
        par_pp2,
        (ced_shape, pp_opts),
        (1, 1),
    )
    replay_only = scale_pp_stage_floor(
        post_ced_geom,
        chip,
        par_pp2,
        (
            rf.StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=geom.sliding_window,
                execution="full",
            ),
            pp_opts,
        ),
        (1, 1),
    )
    assert stage1_ced.serial_estimate_s == pytest.approx(replay_only.serial_estimate_s)

    # Disaggregated solver propagates host_table_residency across DCN capacity.
    table_state = rf.HostTableSpec(
        name="state_tbl",
        layer_ids=(0,),
        elem_count=100_000,
        default_hbm_resident=False,
        shard_axis="tp",
        state_bytes_per_req=1_000_000.0,
    )
    dis_geom = replace(geom, host_tables=(table_state,))
    dis_scen = replace(
        scen_off, execution="full", prefill_draft=False, host_table_residency="host"
    )
    dis_plan = rf.solve_serving_plan(
        dis_geom,
        dtypes,
        chip,
        dis_scen,
        rf.SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=8,
            topologies=(topo,),
        ),
    )
    assert any(c.mode == "disagg" for c in dis_plan.candidates)


def test_prefill_draft_modules_use_mtp_dtypes_for_nvfp4() -> None:
    """Verify prefill-time draft modules resolve BF16 MTP weights on NVFP4 models."""
    config = load_locked_config("qwen3_5_397b_nvfp4.json")
    geometry = rf.from_hf_config(config)
    dtypes = rf.dtypes_from_hf_config(config)
    assert dtypes.w_mtp is not None
    assert dtypes.w_mtp > dtypes.w_expert
    same_weight_dtypes = replace(dtypes, w_mtp=dtypes.w_expert)
    chip = rf.CHIPS["tpu7x"]
    topology = rf.TOPOLOGIES["2x2x1"]
    parallel = rf.Parallel(tp=topology.num_cores, ep=topology.num_cores)
    prefill_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=4096,
        prefill_draft=True,
    )
    floor_with_mtp = rf.step_floor(
        geometry,
        chip,
        parallel,
        prefill_shape,
        rf.FloorOptions(dtypes=dtypes, topology=topology),
    )
    floor_without_mtp = rf.step_floor(
        geometry,
        chip,
        parallel,
        prefill_shape,
        rf.FloorOptions(dtypes=same_weight_dtypes, topology=topology),
    )
    assert floor_with_mtp.hbm_s > floor_without_mtp.hbm_s
    assert floor_with_mtp.matmul_s > floor_without_mtp.matmul_s

    unpadded_hbm_mtp, unpadded_mm_mtp, _, _ = rf.unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        prefill_shape,
        rf.UnpaddedFloorOptions(dtypes=dtypes, zero_weights=False),
    )
    unpadded_hbm_no_mtp, unpadded_mm_no_mtp, _, _ = rf.unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        prefill_shape,
        rf.UnpaddedFloorOptions(dtypes=same_weight_dtypes, zero_weights=False),
    )
    assert unpadded_hbm_mtp > unpadded_hbm_no_mtp
    assert unpadded_mm_mtp > unpadded_mm_no_mtp


def test_compute_w_mtp_draft_spec_uses_resolve_mtp_dtypes_for_nvfp4() -> None:
    """Verify DraftSpec MTP weight bytes resolve BF16 MTP dtypes on NVFP4 configs."""
    config = load_locked_config("qwen3_5_397b_nvfp4.json")
    base_geometry = rf.from_hf_config(config)
    draft_spec = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        num_experts=base_geometry.num_experts,
        top_k=base_geometry.top_k,
        moe_inter=base_geometry.moe_inter,
        shared_inter=base_geometry.shared_inter,
        dense_inter=base_geometry.dense_inter,
    )
    geometry = replace(base_geometry, draft=draft_spec, mtp_layers=0)
    dtypes = rf.dtypes_from_hf_config(config)
    assert dtypes.w_mtp is not None
    assert dtypes.w_mtp > dtypes.w_expert
    same_weight_dtypes = replace(dtypes, w_mtp=dtypes.w_expert)

    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=4, dp=1, pp=1, ep=4)
    layout = rf.SeqKvLayout(seqs_per_dp=1, context=1024, include_mtp_kv=True)
    hbm_with_mtp = memory.hbm_breakdown_per_core_bytes(
        geometry, dtypes, parallel, layout, chip=chip
    )
    hbm_without_mtp = memory.hbm_breakdown_per_core_bytes(
        geometry, same_weight_dtypes, parallel, layout, chip=chip
    )
    assert hbm_with_mtp.weights > hbm_without_mtp.weights

    no_draft_geom = replace(geometry, draft=None, mtp_layers=0)
    base_hbm = memory.hbm_breakdown_per_core_bytes(
        no_draft_geom, dtypes, parallel, layout, chip=chip
    )
    bf16_draft_dtypes = resolve_mtp_dtypes(dtypes)
    expected_full_bf16 = memory.hbm_breakdown_per_core_bytes(
        geometry, bf16_draft_dtypes, parallel, layout, chip=chip
    )
    expected_base_bf16 = memory.hbm_breakdown_per_core_bytes(
        no_draft_geom, bf16_draft_dtypes, parallel, layout, chip=chip
    )
    expected_draft_bytes = expected_full_bf16.weights - expected_base_bf16.weights
    actual_draft_bytes = hbm_with_mtp.weights - base_hbm.weights
    assert actual_draft_bytes == pytest.approx(expected_draft_bytes, rel=1e-9)


def test_draft_layer_geometry_clears_mla_and_indexer_dims_for_gqa_draft() -> None:
    """A full_attention draft on an MLA/DSA target clears inherited MLA/indexer dims."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    target = rf.from_hf_config(base_cfg)
    assert target.kv_lora_rank > 0
    assert target.index_topk > 0
    gqa_draft = rf.DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="full_attention",
        dense_inter=4096,
    )
    draft_geom = rf.geometry.draft_layer_geometry(replace(target, draft=gqa_draft))
    assert draft_geom.kv_lora_rank == 0
    assert draft_geom.q_lora_rank == 0
    assert draft_geom.qk_nope_head_dim == 0
    assert draft_geom.qk_rope_head_dim == 0
    assert draft_geom.v_head_dim == 0
    assert draft_geom.index_n_heads == 0
    assert draft_geom.index_head_dim == 0
    assert draft_geom.index_topk == 0
    expected_kv = kv_bytes_per_token_per_layer(
        replace(draft_geom, layer_types=("gqa", "gqa")),
        rf.Dtypes(),
        rf.Parallel(tp=8),
        "gqa",
    )
    actual_kv = kv_bytes_per_token_per_layer(
        draft_geom,
        rf.Dtypes(),
        rf.Parallel(tp=8),
        "full_attention",
    )
    assert actual_kv == pytest.approx(expected_kv, rel=1e-12)


def test_step_floor_pp_host_table_first_residency_matches_sliced_stages() -> None:
    """Direct step_floor with pp>1 and first residency matches sliced stage costs."""
    four_layers = 4
    table = rf.HostTableSpec(
        name="engram",
        layer_ids=(0, 2),
        elem_count=100_000,
        h2d_bytes_per_tok=8192.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis="none",
        default_hbm_resident=False,
    )
    geom = replace(
        _base_csa2_geometry(),
        num_layers=four_layers,
        layer_types=("full_attention",) * four_layers,
        ffn_kinds=("dense",) * four_layers,
        n_moe_layers=0,
        n_dense_layers=four_layers,
        num_experts=0,
        top_k=0,
        sparse_attn=None,
        host_tables=(table,),
    )
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes()
    shape = rf.StepShape(
        batch=8,
        rows_per_seq=1,
        context=1024,
        host_table_residency="first",
    )
    par_pp2 = rf.Parallel(tp=4, pp=2)
    direct_mods = rf.pass_costs(geom, par_pp2, shape, dtypes, chip=chip)
    direct_tbl = [m for m in direct_mods if m.name == "host_table_engram"]
    assert len(direct_tbl) == 1

    stage0_geom = stage_slice_geometry(geom, 0, 2)
    stage1_geom = stage_slice_geometry(geom, 2, four_layers)
    stage0_mods = rf.pass_costs(
        stage0_geom, rf.Parallel(tp=4, pp=1), shape, dtypes, chip=chip
    )
    stage1_mods = rf.pass_costs(
        stage1_geom, rf.Parallel(tp=4, pp=1), shape, dtypes, chip=chip
    )
    stage0_tbl = next(m for m in stage0_mods if m.name == "host_table_engram")
    stage1_tbl = next(m for m in stage1_mods if m.name == "host_table_engram")
    assert stage0_tbl.pcie_h2d_s == 0.0
    assert stage1_tbl.pcie_h2d_s > 0.0
    assert stage1_tbl.hbm_bytes == 0.0
    assert direct_tbl[0].pcie_h2d_s == pytest.approx(stage1_tbl.pcie_h2d_s, rel=1e-12)
    assert direct_tbl[0].hbm_bytes == pytest.approx(stage1_tbl.hbm_bytes, rel=1e-12)


def test_mxfp8_without_weight_block_size_uses_mxfp8_bytes() -> None:
    """quant_method=mxfp8 without weight_block_size defaults to MXFP8_BYTES."""
    cfg = load_locked_config("qwen3_5_397b_fp8.json")
    text_cfg = dict(cfg["text_config"])
    text_cfg["quantization_config"] = {"quant_method": "mxfp8"}
    mxfp8_cfg = {**cfg, "text_config": text_cfg}
    dtypes = rf.dtypes_from_hf_config(mxfp8_cfg)
    assert dtypes.w_dense_dtype == "mxfp8"
    assert dtypes.w_dense == pytest.approx(_MXFP8_EXPECTED, rel=_UNIT_BYTE_TOL)


def test_draft_spec_derives_kind_and_rejects_unknown_architecture() -> None:
    """Draft config parser derives dspark vs mtp and fails closed on unknown arch."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    eagle_cfg = {
        "architectures": ["Eagle3DraftModel"],
        "model_type": "eagle3",
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "full_attention"],
    }
    eagle_geom = rf.from_hf_config(base_cfg, draft_config=eagle_cfg)
    assert eagle_geom.draft is not None
    assert eagle_geom.draft.kind == "mtp"

    unknown_cfg = {
        "architectures": ["MysterySpeculativeDraftModel"],
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "full_attention"],
    }
    with pytest.raises(rf.UnsupportedArchitectureError, match="Unsupported draft"):
        rf.from_hf_config(base_cfg, draft_config=unknown_cfg)

    unmarked_cfg = {
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "full_attention"],
    }
    with pytest.raises(rf.UnsupportedArchitectureError, match="Draft config must"):
        rf.from_hf_config(base_cfg, draft_config=unmarked_cfg)


def _solve_ctx_for_test(
    geometry: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    scenario: rf.TrafficScenario,
) -> _SolveContext:
    """Build a compact _SolveContext for pure-physics capacity and PP tests."""
    return _build_solve_context_for_crossover(
        (geometry, dtypes, chip), scenario, (), {}
    )


@pytest.mark.parametrize("kv_split_hi", [4, 8])
def test_tp_dcp_span_keeps_attention_weights_and_qkv_flops_invariant_across_kv_split(
    kv_split_hi: int,
) -> None:
    """Verify TP-span DCP scales KV cache without inflating QKV projections."""
    geom = _base_msa_geometry()
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    counts = rf.count_layer_types(geom)
    par_k1 = rf.Parallel(tp=8, kv_split=1)
    par_k8 = rf.Parallel(tp=8, kv_split=kv_split_hi)

    assert memory.compute_w_attn(geom, dtypes, par_k1, counts) == pytest.approx(
        memory.compute_w_attn(geom, dtypes, par_k8, counts)
    )
    kv_k1 = kv_bytes_per_token_per_layer(geom, dtypes, par_k1, "gqa", physical=False)
    kv_k8 = kv_bytes_per_token_per_layer(geom, dtypes, par_k8, "gqa", physical=False)
    assert kv_k8 > kv_k1

    shape = rf.StepShape(batch=4, rows_per_seq=1, context=0)
    gqa_k1 = next(
        m for m in rf.pass_costs(geom, par_k1, shape, dtypes) if m.name == "gqa"
    )
    gqa_k8 = next(
        m for m in rf.pass_costs(geom, par_k8, shape, dtypes) if m.name == "gqa"
    )
    assert gqa_k1.fp8_flops == pytest.approx(gqa_k8.fp8_flops)
    assert gqa_k1.hbm_bytes == pytest.approx(gqa_k8.hbm_bytes)


def test_ced_pp_stage_bounds_boundary_handoff_cached_swa_and_full_hit() -> None:
    """Verify PP CED stage max, boundary handoff, cached SWA, and full hit."""
    geom = replace(_base_csa2_geometry(), sliding_window=1024)
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    par_pp2 = rf.Parallel(tp=4, pp=2)
    par1 = rf.Parallel(tp=4, pp=1)
    stage0 = stage_slice_geometry(geom, 0, 2)
    stage1 = stage_slice_geometry(geom, 2, 4)

    # 1. PP>1 CED pass_costs evaluates per-stage pp=1 slices and returns stage max.
    ced_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=4096,
        prefix_hit_rate=0.0,
        execution="ced",
    )
    mods_pp2 = {
        m.name: m for m in rf.pass_costs(geom, par_pp2, ced_shape, dtypes, chip=chip)
    }
    mods_s0 = {
        m.name: m for m in rf.pass_costs(stage0, par1, ced_shape, dtypes, chip=chip)
    }
    assert mods_pp2["mla"].fp8_flops == pytest.approx(mods_s0["mla"].fp8_flops)

    # 2. PP>1 CED unpadded prefill buckets take stage max across slices.
    scen_ced = rf.TrafficScenario(
        name="ced-pp",
        isl=4096,
        osl=64,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        execution="ced",
    )
    solve_ctx = _solve_ctx_for_test(geom, dtypes, chip, scen_ced)
    bound_in = _context_to_bound_input(solve_ctx, topo, par_pp2)
    _, mm_ced_pp, _, _, _ = _eval_unpadded_prefill_buckets_with_pcie(
        bound_in, par_pp2, topo, zero_weights=False
    )
    unp_opts_s0 = step.UnpaddedFloorOptions(
        dtypes=dtypes,
        topology=topo,
        include_embed=True,
        include_lm_head=False,
    )
    unp_opts_s1 = step.UnpaddedFloorOptions(
        dtypes=dtypes,
        topology=topo,
        include_embed=False,
        include_lm_head=True,
    )
    _, mm_s0, _, _ = step.unpadded_strict_resource_buckets(
        stage0,
        chip,
        par1,
        replace(ced_shape, rows_per_seq=1),
        unp_opts_s0,
    )
    _, mm_s1, _, _ = step.unpadded_strict_resource_buckets(
        stage1,
        chip,
        par1,
        replace(ced_shape, rows_per_seq=1),
        unp_opts_s1,
    )
    assert mm_ced_pp == pytest.approx(max(mm_s0, mm_s1))

    # 3. Stage 0 ending on ced_boundary hands off sliding_window tokens, not full isl.
    fl_pp2 = scale_pp_stage_floor(
        geom,
        chip,
        par_pp2,
        (ced_shape, rf.FloorOptions(dtypes=dtypes, topology=topo)),
        (2, 2),
    )
    handoff_payloads = [
        c.payload for m in fl_pp2.modules for c in m.collectives if c.name == "pp_p2p"
    ]
    assert handoff_payloads
    expected_handoff_payload = float(1024 * geom.hidden * geom.hc_mult) * BF16_BYTES
    assert handoff_payloads[0] == pytest.approx(expected_handoff_payload)

    # 4. CED replay preserves cached SWA up to sliding_window on hit rates.
    half_ced = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=4096,
        prefix_hit_rate=0.5,
        execution="ced",
    )
    half_ref = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=2048,
        prefix_hit_rate=0.5,
        execution="full",
    )
    m_half_ced = {
        m.name: m for m in rf.pass_costs(stage1, par1, half_ced, dtypes, chip=chip)
    }["mla"]
    m_half_ref = {
        m.name: m for m in rf.pass_costs(stage1, par1, half_ref, dtypes, chip=chip)
    }["mla"]
    assert m_half_ced.bf16_flops == pytest.approx(m_half_ref.bf16_flops)

    full_hit_ced = replace(half_ced, prefix_hit_rate=1.0)
    m_full_hit = {
        m.name: m for m in rf.pass_costs(stage1, par1, full_hit_ced, dtypes, chip=chip)
    }["mla"]
    assert m_full_hit.bf16_flops > 0.0
    assert m_full_hit.fp8_flops > 0.0


def test_host_table_pcie_caps_capacity_ceilings_and_resource_bound() -> None:
    """Verify heavy host-table PCIe dominates resource bounds and capacities."""
    table = rf.HostTableSpec(
        name="engram",
        layer_ids=(0, 1),
        elem_count=100_000,
        h2d_bytes_per_tok=16_000_000.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis="none",
        default_hbm_resident=False,
    )
    geom = rf.ModelGeometry(
        hidden=256,
        num_layers=2,
        layer_types=("gqa", "gqa"),
        num_heads=8,
        num_kv_heads=4,
        head_dim=32,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=512,
        vocab=4096,
        mtp_layers=0,
        host_tables=(table,),
    )
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES)
    par1 = rf.Parallel(tp=4, pp=1, ranks_per_chip=chip.cores_per_chip)
    shape = rf.StepShape(batch=4, context=128, host_table_residency="host")
    sf = step.step_floor(
        geom, chip, par1, shape, step.FloorOptions(dtypes=dtypes, topology=topo)
    )
    assert sf.pcie_s > sf.hbm_bound_s
    assert sf.resource_bound_s == pytest.approx(sf.pcie_s)

    # Public 4-tuple stays intact while solver capacity uses PCIe buckets.
    legacy_buckets = step.unpadded_strict_resource_buckets(
        geom,
        chip,
        par1,
        shape,
        step.UnpaddedFloorOptions(dtypes=dtypes, topology=topo),
    )
    assert len(legacy_buckets) == _LEGACY_BUCKET_COUNT

    scen = rf.TrafficScenario(
        name="pcie-cap",
        isl=64,
        osl=65,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        host_table_residency="host",
    )
    solve_ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    par_pp2 = rf.Parallel(tp=2, pp=2, ranks_per_chip=chip.cores_per_chip)
    bound_pp2 = _context_to_bound_input(solve_ctx, topo, par_pp2)
    pp_sf = _eval_pp_bound_decode_cycle(bound_pp2, 3)
    expected_pp_pcie = (3.0 / 2.0) * (
        float(chip.cores_per_chip) * table.h2d_bytes_per_tok / chip.pcie_bw
    )
    assert pp_sf.pcie_s == pytest.approx(expected_pp_pcie)
    assert pp_sf.hard_floor_s >= pp_sf.pcie_s
    _, pp_hard_cycle_s, _, pp_floor_times = _eval_pp_decode_floor_times(
        solve_ctx, _PpDecodeQuery(topo, par_pp2, 3)
    )
    assert pp_hard_cycle_s == pytest.approx(expected_pp_pcie)
    assert pp_floor_times.hard_floor_ms == pytest.approx(
        expected_pp_pcie * UNIT_MILLIS_PER_SECOND
    )
    assert pp_floor_times.hard_floor_ms >= pp_sf.pcie_s * UNIT_MILLIS_PER_SECOND

    bound_pp1 = _context_to_bound_input(solve_ctx, topo, par1)
    pcie_per_tok_req = (
        float(chip.cores_per_chip) * table.h2d_bytes_per_tok / chip.pcie_bw
    )
    pcie_req_s = float(scen.isl + (scen.osl - 1)) * pcie_per_tok_req
    disagg_pcie_s = float(max(scen.isl, scen.osl - 1)) * pcie_per_tok_req
    mixed_rate = _mixed_capacity_work_bound(bound_pp1, 4, instances=1)
    disagg_rate = _disagg_capacity_work_bound(bound_pp1, par1, topo, (1, 1, 4))
    assert mixed_rate <= (1.0 / pcie_req_s) * (1.0 + 1e-6)
    assert disagg_rate <= (1.0 / disagg_pcie_s) * (1.0 + 1e-6)

    pref_opt = _PrefillOption(
        topology=topo,
        parallel=par1,
        ttft_ms=1.0,
        floor_ttft_ms=1.0,
        envelope_ttft_ms=1.0,
        rate_p=1.0,
        hbm_bd=memory.HbmBreakdown(0.0, 0.0, 0.0, 0.0),
        binding="pcie",
    )
    dec_state = _DisaggDecodeState(
        topology=topo,
        parallel=par1,
        w_base_b=0.0,
        b_hbm_max=8,
        kv_bytes_per_tok=1.0,
        physical_batch_cap=8,
        offload_b_per_core=0.0,
    )
    pref_rate = _prefill_unit_capacity_rate(solve_ctx, pref_opt)
    dec_rate = _decode_unit_capacity_rate(solve_ctx, dec_state, 4)
    assert pref_rate <= (1.0 / (float(scen.isl) * pcie_per_tok_req)) * (1.0 + 1e-6)
    assert dec_rate <= (1.0 / (float(scen.osl - 1) * pcie_per_tok_req)) * (1.0 + 1e-6)


def test_csa2_pp_slice_without_local_kv_source_keeps_index_topk_context() -> None:
    """Verify CSA2 non-source PP slices keep index_topk context while draft uses SWA."""
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    draft = rf.DraftSpec(
        kind="dspark",
        num_layers=1,
        layer_kind="csa2",
        sliding_window=1024,
    )
    geom = replace(
        base,
        index_topk=256,
        sliding_window=1024,
        sparse_attn=replace(
            base.sparse_attn,
            kv_source_layer_ids=(3,),
            index_source_layer_ids=(1, 2, 3),
        ),
        draft=draft,
    )
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    shape = rf.StepShape(batch=4, rows_per_seq=1, context=4096)

    stage0 = stage_slice_geometry(geom, 0, 2)
    assert stage0.sparse_attn is not None
    assert not stage0.sparse_attn.kv_source_layer_ids

    fl_s0 = step.step_floor(stage0, chip, par, shape, step.FloorOptions(dtypes=dtypes))
    stage0_no_swa = replace(
        stage0,
        sparse_attn=replace(stage0.sparse_attn, swa_bytes_per_tok=0.0),
    )
    fl_no_swa = step.step_floor(
        stage0_no_swa, chip, par, shape, step.FloorOptions(dtypes=dtypes)
    )
    fl_topk_ref = step.step_floor(
        replace(stage0, sliding_window=0),
        chip,
        par,
        shape,
        step.FloorOptions(dtypes=dtypes),
    )
    mla_s0 = next(m for m in fl_s0.modules if m.name == "mla")
    mla_no_swa = next(m for m in fl_no_swa.modules if m.name == "mla")
    mla_ref = next(m for m in fl_topk_ref.modules if m.name == "mla")
    assert mla_no_swa.bf16_flops == pytest.approx(mla_ref.bf16_flops)
    assert mla_s0.bf16_flops > mla_ref.bf16_flops
    assert not getattr(stage0.sparse_attn, "swa_only_csa2", False)

    draft_geom = rf.draft_layer_geometry(geom)
    assert draft_geom.sparse_attn is not None
    assert getattr(draft_geom.sparse_attn, "swa_only_csa2", False)
    assert draft_geom.sliding_window == _DRAFT_SWA_WINDOW
    fl_draft = step.step_floor(
        draft_geom, chip, par, shape, step.FloorOptions(dtypes=dtypes)
    )
    mla_draft = next(m for m in fl_draft.modules if m.name == "mla")
    assert mla_s0.bf16_flops / 2.0 > mla_draft.bf16_flops > mla_ref.bf16_flops / 2.0


@pytest.mark.parametrize("pcp_degree", [2])
def test_attention_collectives_match_logical_kv_bytes_for_int4_pth_qsa_msa_and_csa2(
    pcp_degree: int,
) -> None:
    """Verify attention collectives match logical KV bytes for sparse/4-bit tiers."""
    chip = rf.CHIPS["tpu7x"]
    int4_dt = rf.Dtypes(
        w_dense=FP8_BYTES, kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE
    )
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES, kv_dtype="fp8")
    pre_shape = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=1024, prefix_hit_rate=0.5
    )
    par_pcp2 = rf.Parallel(tp=4, pcp=pcp_degree)

    # 1. GQA + SWA int4_per_token_head + MSA + QSA pass b_kv_min to collectives.
    gqa_geom = replace(_base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4)
    swa_geom = replace(
        gqa_geom, layer_types=("sliding_attention",) * 4, sliding_window=256
    )
    msa_geom = _base_msa_geometry()
    qsa_geom = _base_qsa_geometry()
    for geom, mod_name, ltype, dtypes, eff_tok in (
        (gqa_geom, "gqa", "gqa", int4_dt, 1024.0),
        (swa_geom, "swa", "swa", int4_dt, 256.0),
        (msa_geom, "gqa", "gqa", int4_dt, 1024.0),
        (qsa_geom, "gqa", "gqa", fp8_dt, 1024.0),
    ):
        mods = {
            m.name: m
            for m in rf.pass_costs(geom, par_pcp2, pre_shape, dtypes, chip=chip)
        }
        pcp_payload = sum(
            c.payload for c in mods[mod_name].collectives if c.name == "pcp_kv_ag"
        )
        b_min = kv_bytes_per_token_per_layer(
            geom, dtypes, par_pcp2, ltype, physical=False, chip=chip
        )
        n_layers = float(
            sum(
                1
                for t in geom.layer_types
                if t in ("gqa", "sliding_attention", "sparse_gqa", "indexed_attention")
            )
        )
        assert pcp_payload == pytest.approx(n_layers * eff_tok * b_min)

    # 2. CSA2 emits PCP collectives per tier (latent, index, SWA) with scales.
    base_csa = _base_csa2_geometry()
    assert base_csa.sparse_attn is not None
    csa_geom = replace(
        base_csa,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_topk=512,
        index_head_dim=128,
        sliding_window=128,
        sparse_attn=replace(
            base_csa.sparse_attn,
            kv_source_layer_ids=(3,),
            index_source_layer_ids=(1, 2, 3),
            index_record_bytes=0.0,
            swa_bytes_per_tok=1024.0,
        ),
    )
    csa_mods = {
        m.name: m
        for m in rf.pass_costs(csa_geom, par_pcp2, pre_shape, int4_dt, chip=chip)
    }
    csa_pcp_payload = sum(
        c.payload for c in csa_mods["mla"].collectives if c.name == "pcp_kv_ag"
    )
    b_latent_min = float(512 + 64) * FP4_BYTES + FP32_BYTES
    b_idx_min = float(128) * FP4_BYTES + INT4_INDEX_SCALE_BYTES
    expected_csa_pcp = (
        1.0 * 1024.0 * b_latent_min + 3.0 * 1024.0 * b_idx_min + 4.0 * 128.0 * 1024.0
    )
    assert csa_pcp_payload == pytest.approx(expected_csa_pcp)


def test_pp_skip_draft_kv_on_offload_preserves_draftless_peak_stage_kv() -> None:
    """Verify PP>1 skip_draft_kv_on_offload matches draftless peak stage KV."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=BF16_BYTES)
    draft = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        dense_inter=512,
        skip_draft_kv_on_offload=True,
    )
    geom_with_draft = rf.ModelGeometry(
        hidden=1024,
        num_layers=4,
        layer_types=("gqa", "gqa", "mla", "mla"),
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        vocab=32000,
        mtp_layers=0,
        kv_lora_rank=128,
        q_lora_rank=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        draft=draft,
    )
    geom_draftless = replace(geom_with_draft, draft=None)
    scen = rf.TrafficScenario(
        name="pp-skip-offload",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=2.0,
        spec_tokens=1,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        kv_offload_gb=64.0,
    )
    par_pp2 = rf.Parallel(tp=2, pp=2, ranks_per_chip=chip.cores_per_chip)
    ctx_draft = _solve_ctx_for_test(geom_with_draft, dtypes, chip, scen)
    ctx_nodraft = _solve_ctx_for_test(
        geom_draftless,
        dtypes,
        chip,
        replace(scen, accept_len=1.0, spec_tokens=None),
    )
    prof_draft = _decode_capacity_profile(ctx_draft, par_pp2)
    prof_nodraft = _decode_capacity_profile(ctx_nodraft, par_pp2)
    assert prof_draft.pp_stage_partition is not None
    assert prof_nodraft.pp_stage_partition is not None

    offload_b = 32.0 * float(1 << 30)
    kv_fit_draft = rf.KvFitInput(
        working_set_batch=8,
        ctx_full=2304,
        hbm_limit_b=float(chip.hbm_bytes),
        w_base_b=prof_nodraft.w_base_b,
        b_kv_phys_core=prof_draft.kv_bytes_core,
        offload_b_per_core=offload_b,
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=prof_draft.fixed_kv_per_seq_b,
        state_per_seq_bytes=0.0,
    )
    kv_fit_nodraft = replace(
        kv_fit_draft,
        b_kv_phys_core=prof_nodraft.kv_bytes_core,
        fixed_kv_per_seq_bytes=prof_nodraft.fixed_kv_per_seq_b,
    )
    cap_draft, _ = memory.kv_capacity_and_hit_rate(
        geom_with_draft, dtypes, par_pp2, 8, kv_fit_draft, chip=chip
    )
    cap_nodraft, _ = memory.kv_capacity_and_hit_rate(
        geom_draftless, dtypes, par_pp2, 8, kv_fit_nodraft, chip=chip
    )
    assert cap_draft == pytest.approx(cap_nodraft)

    pool = rf.PoolMeshPlan(
        role="mixed",
        topology=topo.name,
        instances=1,
        tp=2,
        dp=1,
        ep=1,
        pp=2,
        pcp=1,
        kv_split=1,
        mesh_axes=(1, 1, 1, 1),
        chips_per_instance=4,
        hbm_weights_gb=1.0,
        hbm_kv_gb=10.0,
        hbm_state_gb=0.0,
        hbm_used_gb=11.0,
        hbm_limit_gb=96.0,
        kv_offload_gb=64.0,
        pp_layer_partition=prof_draft.pp_stage_partition,
    )
    lookup_draft = _KvPartsLookup(
        geom_with_draft,
        dtypes,
        chip,
        _KvLookupOptions(kv_offload_enabled=True),
    )
    lookup_nodraft = _KvPartsLookup(
        geom_draftless,
        dtypes,
        chip,
        _KvLookupOptions(kv_offload_enabled=True),
    )
    assert lookup_draft.offload_kv_parts(pool, 2304) == pytest.approx(
        lookup_nodraft.offload_kv_parts(pool, 2304)
    )


@pytest.mark.parametrize("mtp_layers_count", [2, 4])
def test_multilayer_mtp_draft_runs_one_layer_and_one_fc_in_decode_and_prefill_draft(
    mtp_layers_count: int,
) -> None:
    """Verify multi-layer MTP DraftSpec runs 1 layer and 1 FC per draft step."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    draft_1 = rf.DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        dense_inter=512,
        fc_in_mult=2,
    )
    draft_4 = replace(draft_1, num_layers=mtp_layers_count)
    base_geom = replace(
        _base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4
    )
    g1 = replace(base_geom, draft=draft_1)
    g4 = replace(base_geom, draft=draft_4)
    opts = step.FloorOptions(dtypes=dtypes)

    dec_1 = step.spec_cycle_floor(
        g1, chip, par, step.SpecShape(batch=4, context=128, spec_k=3), opts
    )
    dec_4 = step.spec_cycle_floor(
        g4, chip, par, step.SpecShape(batch=4, context=128, spec_k=3), opts
    )
    assert dec_4.serial_estimate_s == pytest.approx(dec_1.serial_estimate_s)

    pre_shape = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=1024, prefill_draft=True
    )
    pre_1 = step.step_floor(g1, chip, par, pre_shape, opts)
    pre_4 = step.step_floor(g4, chip, par, pre_shape, opts)
    assert pre_4.serial_estimate_s == pytest.approx(pre_1.serial_estimate_s)


def test_pp_host_table_costs_preserve_disjoint_stage_pcie() -> None:
    """Verify PP>1 host-table costs preserve disjoint stage PCIe overhead."""
    stage0_heavy_hbm = rf.HostTableSpec(
        name="heavy_hbm",
        layer_ids=(0,),
        elem_count=100_000_000,
        h2d_bytes_per_tok=0.0,
        state_bytes_per_req=0.0,
        dense_proj_params=20_000_000,
        shard_axis="none",
        default_hbm_resident=True,
    )
    stage1_pcie = rf.HostTableSpec(
        name="offload_tbl",
        layer_ids=(3,),
        elem_count=100_000,
        h2d_bytes_per_tok=1024.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis="none",
        default_hbm_resident=False,
    )
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        host_tables=(stage0_heavy_hbm, stage1_pcie),
    )
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES)
    par_pp2 = rf.Parallel(tp=4, pp=2)
    shape = rf.StepShape(batch=8, context=128, host_table_residency="auto")
    fl = step.step_floor(geom, chip, par_pp2, shape, step.FloorOptions(dtypes=dtypes))
    expected_pcie = (
        float(8 * chip.cores_per_chip) * stage1_pcie.h2d_bytes_per_tok / chip.pcie_bw
    )
    assert fl.pcie_s == pytest.approx(expected_pcie)


def test_draft_kv_dtypes_honors_flag_kv_source() -> None:
    """Verify --kv-dtype preserves draft_kv_dtype and --draft-kv-dtype overrides."""
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=rf.DraftSpec(
            kind="mtp", num_layers=1, layer_kind="full_attention", draft_kv_dtype="fp8"
        ),
    )
    flag_bf16 = rf.Dtypes(kv=BF16_BYTES, kv_dtype="bf16", kv_source="flag")
    preserved = modules.draft_kv_dtypes(geom, flag_bf16)
    assert preserved.kv_dtype == "fp8"
    assert preserved.kv == pytest.approx(FP8_BYTES)

    override_bf16 = replace(flag_bf16, draft_kv_dtype="bf16", draft_kv_source="flag")
    overridden = modules.draft_kv_dtypes(geom, override_bf16)
    assert overridden.kv_dtype == "bf16"
    assert overridden.kv == pytest.approx(BF16_BYTES)

    unset_geom = replace(
        geom,
        draft=rf.DraftSpec(
            kind="mtp", num_layers=1, layer_kind="full_attention", draft_kv_dtype=""
        ),
    )
    inherited = modules.draft_kv_dtypes(unset_geom, flag_bf16)
    assert inherited.kv_dtype == "bf16"
    assert inherited.kv == pytest.approx(BF16_BYTES)


def test_prefill_draft_unpadded_capacity_stays_finite_for_short_isl() -> None:
    """Verify unpadded strict prefill_draft stays finite when isl < pcp."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    geom_with_draft = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=rf.DraftSpec(
            kind="dspark", num_layers=1, layer_kind="full_attention", fc_in_mult=2
        ),
    )
    par_pcp2 = rf.Parallel(tp=4, pcp=2, ranks_per_chip=chip.cores_per_chip)
    opts = step.UnpaddedFloorOptions(dtypes=dtypes, topology=topo, zero_weights=True)
    short_shape = rf.StepShape(
        batch=0, rows_per_seq=1, context=0, prefill_tokens=1, prefill_draft=True
    )
    mods_short, _ = _eval_unpadded_modules(
        geom_with_draft, chip, par_pcp2, short_shape, opts
    )
    draft_fc = next(m for m in mods_short if m.name == "draft_fc")
    assert (draft_fc.strict_fp8_flops + draft_fc.strict_bf16_flops) > 0.0
    _, mm_nodraft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp2, replace(short_shape, prefill_draft=False), opts
    )
    _, mm_draft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp2, short_shape, opts
    )
    assert mm_draft > mm_nodraft

    scen = rf.TrafficScenario(
        name="short-isl-prefill-draft",
        isl=1,
        osl=1,
        prefix_hit_rate=0.0,
        accept_len=2.0,
        spec_tokens=3,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        prefill_draft=True,
    )
    ctx = _solve_ctx_for_test(geom_with_draft, dtypes, chip, scen)
    bound_in = _context_to_bound_input(ctx, topo, par_pcp2)
    cap_rate = _mixed_capacity_work_bound(bound_in, 1, instances=1)
    assert math.isfinite(cap_rate)

    pcp_eight = 8
    isl_short = 1
    isl_eight = 8
    par_pcp8 = rf.Parallel(tp=1, pcp=pcp_eight, ranks_per_chip=chip.cores_per_chip)
    shape_1_nodraft = replace(
        short_shape, prefill_tokens=isl_short, prefill_draft=False
    )
    shape_1_draft = replace(short_shape, prefill_tokens=isl_short, prefill_draft=True)
    shape_8_nodraft = replace(
        short_shape, prefill_tokens=isl_eight, prefill_draft=False
    )
    shape_8_draft = replace(short_shape, prefill_tokens=isl_eight, prefill_draft=True)
    _, mm_1_nodraft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp8, shape_1_nodraft, opts
    )
    _, mm_1_draft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp8, shape_1_draft, opts
    )
    _, mm_8_nodraft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp8, shape_8_nodraft, opts
    )
    _, mm_8_draft, _, _ = step.unpadded_strict_resource_buckets(
        geom_with_draft, chip, par_pcp8, shape_8_draft, opts
    )
    draft_inc_1 = mm_1_draft - mm_1_nodraft
    draft_inc_8 = mm_8_draft - mm_8_nodraft
    assert draft_inc_8 > draft_inc_1 > 0.0

    mods_pcp8_1, _ = _eval_unpadded_modules(
        geom_with_draft, chip, par_pcp8, shape_1_draft, opts
    )
    mods_pcp8_8, _ = _eval_unpadded_modules(
        geom_with_draft, chip, par_pcp8, shape_8_draft, opts
    )
    fc_1 = next(m for m in mods_pcp8_1 if m.name == "draft_fc")
    fc_8 = next(m for m in mods_pcp8_8 if m.name == "draft_fc")
    fc_1_flops = fc_1.strict_fp8_flops + fc_1.strict_bf16_flops
    fc_8_flops = fc_8.strict_fp8_flops + fc_8.strict_bf16_flops
    assert fc_1_flops == pytest.approx(fc_8_flops / float(pcp_eight), rel=1e-6)
    lm_1 = next(m for m in mods_pcp8_1 if m.name == "draft_lm_head")
    lm_time_s = lm_1.strict_bf16_flops / chip.bf16_flops
    assert (draft_inc_1 - lm_time_s) == pytest.approx(
        (draft_inc_8 - lm_time_s) / float(pcp_eight), rel=0.05
    )


def _direct_pp_stage_floor_no_cache(
    arch: tuple[rf.ModelGeometry, rf.ChipSpec, rf.Parallel],
    shape: rf.StepShape,
    pp_part: tuple[int, ...],
    opts: step.FloorOptions,
    *,
    reduce: str = "sum",
) -> step.StepFloor:
    """Evaluate exact PP stage floor stage-by-stage without stage-cache aliasing."""
    geometry, chip, parallel = arch
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0
    par_stage = replace(parallel, pp=1)
    n_stages = len(pp_part)
    stages: list[step.StepFloor] = []
    pos = 0
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        is_first = stage_idx == 0
        is_last = stage_idx == n_stages - 1
        stage_geom = stage_slice_geometry(geometry, pos, end_idx)
        mods = modules.pass_costs(
            stage_geom,
            par_stage,
            shape,
            opts.dtypes,
            mxu_m_tile=chip.mxu_m_tile,
            mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
            mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
            activation_model=opts.activation_model,
            fp8_to_bf16_ratio=fp8_ratio,
            chip=chip,
        )
        filtered = [
            mod
            for mod in mods
            if (mod.name != "embed" or is_first) and (mod.name != "lm_head" or is_last)
        ]
        if is_last:
            filtered.extend(
                step.prefill_draft_modules(geometry, chip, parallel, shape, opts)
            )
        else:
            handoff_shape = _stage_handoff_shape(stage_geom, shape)
            filtered.extend(_pp_handoff_mods(stage_geom, chip, parallel, handoff_shape))
        stages.append(
            combine_modules(
                tuple(filtered),
                chip,
                opts.collective_latency_s,
                topology=opts.topology,
                parallel=parallel,
            )
        )
        pos = end_idx
    reduce_lit = "sum" if reduce == "sum" else "max"
    return _merge_stage_floors(stages, reduce=reduce_lit)


def test_ced_handoff_pp_stage_cache_avoids_stage_collision() -> None:
    """Verify U-15 stage cache keys keep CED handoff boundaries distinct."""
    num_layers_val = 40
    ced_boundary_val = 16
    pp_degree = 10
    stage_layers = 4
    sw_val = 128
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    kv_ids = tuple(idx for idx in range(num_layers_val) if idx < ced_boundary_val)
    geom40 = replace(
        base,
        num_layers=num_layers_val,
        layer_types=("mla",) * num_layers_val,
        ffn_kinds=("moe",) * num_layers_val,
        n_moe_layers=num_layers_val,
        n_dense_layers=0,
        sliding_window=sw_val,
        sparse_attn=replace(
            base.sparse_attn,
            kv_source_layer_ids=kv_ids,
            index_source_layer_ids=kv_ids,
            ced_boundary=ced_boundary_val,
        ),
    )
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=pp_degree, ranks_per_chip=chip.cores_per_chip)
    pp_part = (stage_layers,) * pp_degree
    opts = step.FloorOptions(dtypes=dtypes)
    pref_small = 512
    pref_large = 4096
    hit_half = 0.5
    for prefill_toks, hit_rate, reduce_mode in itertools.product(
        (pref_small, pref_large),
        (0.0, hit_half),
        ("sum", "max"),
    ):
        ced_shape = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=prefill_toks,
            prefix_hit_rate=hit_rate,
            execution="ced",
        )
        reduce_lit = "sum" if reduce_mode == "sum" else "max"
        cached = scale_pp_stage_floor(
            geom40, chip, par, (ced_shape, opts), pp_part, reduce=reduce_lit
        )
        direct = _direct_pp_stage_floor_no_cache(
            (geom40, chip, par), ced_shape, pp_part, opts, reduce=reduce_lit
        )
        assert cached.ici_s == pytest.approx(direct.ici_s), (
            prefill_toks,
            hit_rate,
            reduce_mode,
        )
        assert cached.serial_estimate_s == pytest.approx(direct.serial_estimate_s), (
            prefill_toks,
            hit_rate,
            reduce_mode,
        )


def test_draft_kv_offload_and_include_mtp_kv_rule_grid() -> None:
    """Verify U-30 fixed draft KV offload skip and U-32 include_mtp_kv gating."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, kv_split=1, ranks_per_chip=chip.cores_per_chip)
    ctx_len = 4096
    sw_draft = 512
    dense_dim = 1024
    qsa_base = _qsa_only_geometry()
    base_no_draft = replace(qsa_base, num_kv_heads=4, draft=None)
    for (
        draft_kind,
        layer_kind,
        skip_offload,
        offload_on,
        include_mtp,
    ) in itertools.product(
        ("mtp", "dspark"),
        ("sliding_attention", "indexed_attention", "full_attention"),
        (False, True),
        (False, True),
        (False, True),
    ):
        draft = rf.DraftSpec(
            kind=draft_kind,
            num_layers=2,
            layer_kind=layer_kind,
            dense_inter=dense_dim,
            sliding_window=sw_draft if layer_kind == "sliding_attention" else 0,
            skip_draft_kv_on_offload=skip_offload,
        )
        geom = replace(base_no_draft, draft=draft)
        lin, fix = memory.kv_bytes_per_core_parts(
            geom,
            dtypes,
            par,
            ctx_len,
            include_mtp_kv=include_mtp,
            chip=chip,
            kv_offload_enabled=offload_on,
        )
        lin_base, fix_base = memory.kv_bytes_per_core_parts(
            base_no_draft,
            dtypes,
            par,
            ctx_len,
            include_mtp_kv=include_mtp,
            chip=chip,
            kv_offload_enabled=offload_on,
        )
        bd = rf.hbm_breakdown_per_core_bytes(
            geom,
            dtypes,
            par,
            rf.SeqKvLayout(
                2, ctx_len, include_mtp_kv=include_mtp, kv_offload_enabled=offload_on
            ),
            chip=chip,
        )
        bd_base = rf.hbm_breakdown_per_core_bytes(
            base_no_draft,
            dtypes,
            par,
            rf.SeqKvLayout(
                2, ctx_len, include_mtp_kv=include_mtp, kv_offload_enabled=offload_on
            ),
            chip=chip,
        )
        cell = (draft_kind, layer_kind, skip_offload, offload_on, include_mtp)
        if not include_mtp:
            assert lin == pytest.approx(lin_base), cell
            assert fix == pytest.approx(fix_base), cell
            assert bd.kv == pytest.approx(bd_base.kv), cell
            assert bd.state == pytest.approx(bd_base.state), cell
        elif skip_offload and offload_on:
            assert lin == pytest.approx(lin_base), cell
            assert fix == pytest.approx(fix_base), cell
            assert bd.kv > bd_base.kv or layer_kind == "indexed_attention", cell
        else:
            assert (lin > lin_base) or (fix > fix_base), cell


def test_host_table_dp_local_vs_tp_chip_pcie_equivalence() -> None:
    """Verify U-33 dp_local PCIe H2D matches chip token count without 2x inflation."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, w_aux=FP8_BYTES)
    batch_base = 8
    h2d_per_tok = 12_672.0
    tbl_elems = 1_000_000
    for shard_axis, residency in itertools.product(
        ("tp", "dp_local"),
        ("host", "first", "hbm"),
    ):
        tbl = rf.HostTableSpec(
            name="engram_test",
            layer_ids=(0, 1),
            elem_count=tbl_elems,
            h2d_bytes_per_tok=h2d_per_tok,
            shard_axis=shard_axis,
            default_hbm_resident=False,
        )
        geom = replace(
            _base_msa_geometry(),
            sparse_attn=None,
            layer_types=("gqa",) * 4,
            host_tables=(tbl,),
        )
        par_tp2 = rf.Parallel(tp=2, dp=1, ranks_per_chip=chip.cores_per_chip)
        par_dp2 = rf.Parallel(tp=1, dp=2, ranks_per_chip=chip.cores_per_chip)
        sh_tp2 = rf.StepShape(
            batch=batch_base, context=1024, host_table_residency=residency
        )
        sh_dp2 = rf.StepShape(
            batch=batch_base // 2, context=1024, host_table_residency=residency
        )
        pcie_tp2 = sum(
            m.pcie_h2d_s
            for m in modules.pass_costs(geom, par_tp2, sh_tp2, dtypes, chip=chip)
        )
        pcie_dp2 = sum(
            m.pcie_h2d_s
            for m in modules.pass_costs(geom, par_dp2, sh_dp2, dtypes, chip=chip)
        )
        cell = (shard_axis, residency)
        assert pcie_tp2 == pytest.approx(pcie_dp2), cell
        if residency == "hbm":
            assert pcie_tp2 == 0.0, cell
        else:
            offload_scale = 0.5 if residency == "first" else 1.0
            expected = offload_scale * float(batch_base) * h2d_per_tok / chip.pcie_bw
            assert pcie_tp2 == pytest.approx(expected), cell


def test_prefill_draft_spec_k_gate_and_ced_replay_slice() -> None:
    """Verify U-34 spec_k=0 gate and U-35 CED replay slice on draft prefill."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par_tp8 = rf.Parallel(tp=8, ranks_per_chip=chip.cores_per_chip)
    sw_val = 256
    pref_val = 4096
    hit_half = 0.5
    base_csa = replace(_base_csa2_geometry(), sliding_window=sw_val)
    draft_dspark = rf.DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="full_attention",
        dense_inter=1024,
        block_size=4,
    )
    geom = replace(base_csa, draft=draft_dspark)

    # U-34: bound_ttft_ms and envelope_ttft_ms ignore prefill_draft when accept_len=1.0.
    scen_al1_off = rf.TrafficScenario(
        name="u34-al1-off",
        isl=pref_val,
        osl=128,
        prefix_hit_rate=hit_half,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
        prefill_draft=False,
    )
    scen_al1_on = replace(scen_al1_off, name="u34-al1-on", prefill_draft=True)
    assert rf.bound_ttft_ms(
        geom,
        dtypes,
        chip,
        scen_al1_on,
        prefill_par=par_tp8,
        prefill_topo=topo,
    ) == pytest.approx(
        rf.bound_ttft_ms(
            geom,
            dtypes,
            chip,
            scen_al1_off,
            prefill_par=par_tp8,
            prefill_topo=topo,
        )
    )
    assert rf.envelope_ttft_ms(
        geom,
        dtypes,
        chip,
        scen_al1_on,
        prefill_par=par_tp8,
        prefill_topo=topo,
    ) == pytest.approx(
        rf.envelope_ttft_ms(
            geom,
            dtypes,
            chip,
            scen_al1_off,
            prefill_par=par_tp8,
            prefill_topo=topo,
        )
    )

    # U-35: execution="ced" + prefill_draft=True slices draft tokens to CED replay.
    for draft_kind, hit_rate in itertools.product(("mtp", "dspark"), (0.0, hit_half)):
        g_kind = replace(
            base_csa,
            draft=replace(draft_dspark, kind=draft_kind),
        )
        sh_full = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=pref_val,
            prefix_hit_rate=hit_rate,
            execution="full",
            prefill_draft=True,
        )
        sh_ced = replace(sh_full, execution="ced")
        fl_full = step.step_floor(
            g_kind, chip, par_tp8, sh_full, step.FloorOptions(dtypes=dtypes)
        )
        fl_ced = step.step_floor(
            g_kind, chip, par_tp8, sh_ced, step.FloorOptions(dtypes=dtypes)
        )
        fc_full = next(m for m in fl_full.modules if m.name == "draft_fc")
        fc_ced = next(m for m in fl_ced.modules if m.name == "draft_fc")
        fc_full_tot = fc_full.bf16_flops + fc_full.fp8_flops
        fc_ced_tot = fc_ced.bf16_flops + fc_ced.fp8_flops
        assert 0.0 < fc_ced_tot < fc_full_tot, (draft_kind, hit_rate)


def test_ced_replay_shape_never_undercharges_inside_window() -> None:
    """Verify U-36 CED replay never undercharges inside window or 1-ULP round."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ranks_per_chip=chip.cores_per_chip)
    sw_val = 128
    geom = replace(_base_csa2_geometry(), sliding_window=sw_val)
    pref_grid = (1, 64, 128, 129, 256, 512)
    hit_grid = (0.0, 0.5, 0.75, 0.95, 1.0)
    for prefill_toks, hit_rate in itertools.product(pref_grid, hit_grid):
        sh_full = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=prefill_toks,
            prefix_hit_rate=hit_rate,
            execution="full",
        )
        sh_ced = replace(sh_full, execution="ced")
        cached = max(0, round(prefill_toks * hit_rate))
        raw_uncached = max(0, math.ceil(prefill_toks * (1.0 - hit_rate)))
        fl_full = step.step_floor(
            geom, chip, par, sh_full, step.FloorOptions(dtypes=dtypes)
        )
        fl_ced = step.step_floor(
            geom, chip, par, sh_ced, step.FloorOptions(dtypes=dtypes)
        )
        if cached <= sw_val and raw_uncached <= sw_val:
            assert fl_ced.serial_estimate_s == pytest.approx(
                fl_full.serial_estimate_s
            ), (
                prefill_toks,
                hit_rate,
            )
    # 1-ULP IEEE-754 protection at hit=1.0 past sliding window keeps 1 query row.
    assert geom.sparse_attn is not None
    geom_post = replace(geom, sparse_attn=replace(geom.sparse_attn, ced_post_only=True))
    fl_cap_ref = step.step_floor(
        geom_post,
        chip,
        par,
        rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=sw_val + 1,
            prefix_hit_rate=1.0,
            execution="full",
        ),
        step.FloorOptions(dtypes=dtypes),
    )
    mla_ref = next(m for m in fl_cap_ref.modules if m.name == "mla")
    for over_toks in (sw_val + 1, sw_val * 2, sw_val * 4):
        fl_over = step.step_floor(
            geom_post,
            chip,
            par,
            rf.StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=over_toks,
                prefix_hit_rate=1.0,
                execution="ced",
            ),
            step.FloorOptions(dtypes=dtypes),
        )
        mla_over = next(m for m in fl_over.modules if m.name == "mla")
        assert mla_over.fp8_flops == pytest.approx(mla_ref.fp8_flops), over_toks


@pytest.mark.parametrize(
    ("bad_draft", "match_txt"),
    [
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [60]},
            "out of 0-based range",
        ),
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [-1]},
            "out of 0-based range",
        ),
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [3, 3]},
            "Duplicate",
        ),
        (
            {
                "num_hidden_layers": 5,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
            },
            "must match draft num_hidden_layers",
        ),
        (
            {"num_hidden_layers": 2, "dspark_block_size": 0},
            "dspark_block_size must be >= 1",
        ),
        (
            {"num_hidden_layers": 2, "dspark_block_size": -2},
            "dspark_block_size must be >= 1",
        ),
        (
            {
                "num_hidden_layers": 2,
                "dspark_n_routed_experts": 64,
                "dspark_num_experts_per_tok": 0,
            },
            "0 < top_k <= num_experts",
        ),
        (
            {
                "num_hidden_layers": 2,
                "dspark_n_routed_experts": 64,
                "dspark_num_experts_per_tok": 128,
            },
            "0 < top_k <= num_experts",
        ),
    ],
    ids=[
        "target-oob-high",
        "target-oob-neg",
        "target-dup",
        "layer-types-len-mismatch",
        "block-size-zero",
        "block-size-neg",
        "moe-topk-zero",
        "moe-topk-exceeds-experts",
    ],
)
def test_companion_draft_config_validation_rules(
    bad_draft: dict[str, object],
    match_txt: str,
) -> None:
    """Verify U-37 companion draft config validation rejects invalid configs."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    with pytest.raises(ValueError, match=match_txt):
        rf.from_hf_config(base_cfg, draft_config=bad_draft)


def test_ffn_dense_unpack_follows_ffn_dense_dtype_not_attn_dense() -> None:
    """Verify S4-H1 unpack FLOPs on shared-expert and dense MLP follow ffn_dense."""
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=8, moe="ep", ep=8, ranks_per_chip=chip.cores_per_chip)
    geom_moe = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    geom_dense = replace(
        geom_moe,
        num_layers=2,
        layer_types=("gqa", "gqa"),
        ffn_kinds=("dense", "dense"),
        n_moe_layers=0,
        n_dense_layers=2,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        mtp_layers=0,
    )
    dt_split = rf.Dtypes(
        w_dense=NVFP4_BYTES,
        w_dense_dtype="nvfp4",
        w_expert=NVFP4_BYTES,
        w_expert_dtype="nvfp4",
        w_ffn_dense=BF16_BYTES,
        w_ffn_dense_dtype="bf16",
        act="a8",
    )
    dt_bf16_ref = replace(dt_split, w_dense=BF16_BYTES, w_dense_dtype="bf16")
    sh = rf.StepShape(batch=4, rows_per_seq=1, context=128)
    for g_case, mod_name in ((geom_moe, "moe"), (geom_dense, "mlp")):
        fl_split = step.step_floor(
            g_case, chip, par, sh, step.FloorOptions(dtypes=dt_split)
        )
        fl_ref = step.step_floor(
            g_case, chip, par, sh, step.FloorOptions(dtypes=dt_bf16_ref)
        )
        mod_split = next(m for m in fl_split.modules if m.name == mod_name)
        mod_ref = next(m for m in fl_ref.modules if m.name == mod_name)
        assert mod_split.vector_flops == pytest.approx(mod_ref.vector_flops), mod_name
        assert mod_split.strict_vector_flops == pytest.approx(
            mod_ref.strict_vector_flops
        ), mod_name


def test_s4_h4_execution_and_residency_propagated_across_solver_paths() -> None:
    """Verify S4-H4 propagates execution and host_table_residency across solver/PP."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    heavy_h2d_per_tok = 16_000_000.0
    tbl = rf.HostTableSpec(
        name="engram_h4",
        layer_ids=(0, 1, 2, 3),
        elem_count=_HOST_TABLE_L0_ELEMS,
        h2d_bytes_per_tok=heavy_h2d_per_tok,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom = replace(_base_csa2_geometry(), host_tables=(tbl,))
    for pp_deg, residency in itertools.product((1, 2), ("host", "hbm")):
        scen = rf.TrafficScenario(
            name=f"s4h4-pp{pp_deg}-{residency}",
            isl=4096,
            osl=128,
            prefix_hit_rate=0.0,
            accept_len=2.0,
            think_time_s=0.0,
            concurrencies=(4,),
            kv_working_set_turns=1.0,
            execution="ced",
            host_table_residency=residency,
        )
        ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
        par = rf.Parallel(tp=2, pp=pp_deg, ranks_per_chip=chip.cores_per_chip)
        bound_in = _context_to_bound_input(ctx, topo, par)
        dec_serial, dec_hard, _binding, dec_times = _eval_pp_decode_floor_times(
            ctx, _PpDecodeQuery(topo, par, 4)
        )
        dec_cycle = _eval_pp_bound_decode_cycle(bound_in, 4)
        assert dec_serial > 0.0, (pp_deg, residency)
        assert dec_hard > 0.0, (pp_deg, residency)
        if residency == "host":
            assert dec_cycle.pcie_s > 0.0, (pp_deg, residency)
            assert dec_times.binding == "pcie", (pp_deg, residency)
        else:
            assert dec_cycle.pcie_s == 0.0, (pp_deg, residency)
            assert dec_times.binding != "pcie", (pp_deg, residency)


def test_stage_steady_state_cap_includes_linear_draft_kv() -> None:
    """Check _stage_steady_state_cap accounts for linear draft KV when spec_k > 0."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g_draft = replace(
        bundle.geometry,
        draft=DraftSpec(
            kind="dspark",
            num_layers=16,
            layer_kind="full_attention",
            sliding_window=0,
            dense_inter=4096,
        ),
    )
    scenario = make_scenario(
        "d3-draft-cap", isl=32768, osl=4096, accept_len=3.0, concurrencies=(256,)
    )
    chip = rf.CHIPS["tpu7x"]
    ctx_draft = replace(
        _solve_ctx_for_test(g_draft, bundle.dtypes, chip, scenario),
        spec_k=2,
    )
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    cap_with_draft = _stage_steady_state_cap(ctx_draft, g_draft, par, (50e9, 0.0))
    g_nodraft = replace(g_draft, draft=None)
    ctx_nodraft = replace(ctx_draft, geometry=g_nodraft)
    cap_nodraft = _stage_steady_state_cap(ctx_nodraft, g_nodraft, par, (50e9, 0.0))
    assert cap_with_draft < cap_nodraft * 0.75


def test_offload_pcie_loops_honor_skip_draft_kv() -> None:
    """Check mixed, disagg prefill, and pair decode PCIe loops honor skip_draft_kv."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    g4 = replace(
        slice_geometry_layers(bundle.geometry, 0, 4),
        num_layers=4,
        layer_types=("full_attention",) * 4,
        ffn_kinds=("moe",) * 4,
        n_moe_layers=4,
        n_dense_layers=0,
        first_k_dense_replace=0,
        compress_ratios=(),
        indexer_types=(),
    )
    d_skip = DraftSpec(
        kind="dspark",
        num_layers=4,
        layer_kind="full_attention",
        sliding_window=0,
        dense_inter=4096,
        skip_draft_kv_on_offload=True,
    )
    d_noskip = replace(d_skip, skip_draft_kv_on_offload=False)
    scenario = make_scenario(
        "d8-offload-skip",
        isl=65536,
        osl=64,
        prefix_hit_rate=0.90,
        accept_len=3.0,
        concurrencies=(16,),
        kv_offload_gb=2048.0,
        kv_working_set_turns=50.0,
    )
    opts = rf.SolveOptions(mode="mixed", max_chips=4, hbm_utilization=0.06)
    p_skip = rf.solve_serving_plan(
        replace(g4, draft=d_skip), bundle.dtypes, chip, scenario, opts
    )
    p_noskip = rf.solve_serving_plan(
        replace(g4, draft=d_noskip), bundle.dtypes, chip, scenario, opts
    )

    def _k(pt: rf.ParetoPoint) -> tuple[object, ...]:
        """Extract structural decode-pool key for comparing skip-offload candidates."""
        d = pt.decode_pool
        return (
            d.topology,
            d.tp,
            d.dp,
            d.ep,
            d.pp,
            d.pcp,
            d.kv_split,
            d.moe_dispatch,
            d.residual,
        )

    hit_diff_tol = 1e-4
    m_s = {
        _k(pt): (pt.effective_prefix_hit_rate, pt.est_ttft_ms)
        for pt in p_skip.candidates
    }
    m_n = {
        _k(pt): (pt.effective_prefix_hit_rate, pt.est_ttft_ms)
        for pt in p_noskip.candidates
    }
    shared = [
        k
        for k in set(m_s) & set(m_n)
        if m_s[k][0] is not None
        and m_n[k][0] is not None
        and abs(m_s[k][0] - m_n[k][0]) < hit_diff_tol
    ]
    assert shared
    assert any(m_s[k][1] < m_n[k][1] - 0.5 for k in shared)

    # Also exercise disagg prefill + pair decode offload paths
    opts_disagg = rf.SolveOptions(
        mode="disagg", max_chips=8, include_pairs=True, hbm_utilization=0.06
    )
    pd_skip = rf.solve_serving_plan(
        replace(g4, draft=d_skip), bundle.dtypes, chip, scenario, opts_disagg
    )
    pd_noskip = rf.solve_serving_plan(
        replace(g4, draft=d_noskip), bundle.dtypes, chip, scenario, opts_disagg
    )
    ps_map = {
        (
            r.pool.topology,
            r.pool.tp,
            r.pool.ep,
            r.pool.pp,
            r.pool.pcp,
            r.pool.residual,
        ): (
            r.effective_prefix_hit_rate,
            r.ttft_ms,
        )
        for r in pd_skip.prefill_pools
    }
    pn_map = {
        (
            r.pool.topology,
            r.pool.tp,
            r.pool.ep,
            r.pool.pp,
            r.pool.pcp,
            r.pool.residual,
        ): (
            r.effective_prefix_hit_rate,
            r.ttft_ms,
        )
        for r in pd_noskip.prefill_pools
    }
    shared_p = [
        k
        for k in set(ps_map) & set(pn_map)
        if ps_map[k][0] is not None
        and pn_map[k][0] is not None
        and abs(ps_map[k][0] - pn_map[k][0]) < hit_diff_tol
    ]
    assert shared_p
    assert any(ps_map[k][1] < pn_map[k][1] - 0.5 for k in shared_p)


def test_ced_pp_gt_one_includes_pp_p2p_collectives() -> None:
    """Check pass_costs with execution='ced' and PP > 1 includes pp_p2p collectives."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g_ced = replace(
        slice_geometry_layers(bundle.geometry, 0, 16),
        num_layers=16,
        layer_types=("sliding_attention",) * 8 + ("full_attention",) * 8,
        sliding_window=512,
        sparse_attn=SparseAttnSpec(
            kind="csa2",
            candidate_scan_cap=2048,
            ced_boundary=8,
        ),
    )
    chip = rf.CHIPS["tpu7x"]
    mods = modules.pass_costs(
        g_ced,
        rf.Parallel(tp=4, pp=4, ep=4, moe="ep"),
        rf.StepShape(batch=0, prefill_tokens=8192, execution="ced"),
        bundle.dtypes,
        chip=chip,
    )
    assert any(
        coll.name == "pp_p2p" and coll.kind == "p2p"
        for mod in mods
        for coll in mod.collectives
    )


def test_host_table_all_layers_residency_first() -> None:
    """Check layer_ids=() host tables under residency='first' keep layer 0 in HBM."""
    ht = HostTableSpec(
        name="all_layer_tbl",
        elem_count=40_000_000_000,
        h2d_bytes_per_tok=8192.0,
        layer_ids=(),
        default_hbm_resident=False,
    )
    frac_16 = host_table_hbm_fraction(ht, 0, "first", num_layers=16)
    assert frac_16 == pytest.approx(1.0 / 16.0)
    assert host_table_hbm_fraction(ht, 1, "first", num_layers=16) == 0.0
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g16 = replace(slice_geometry_layers(bundle.geometry, 0, 16), host_tables=(ht,))
    s0 = slice_geometry_layers(g16, 0, 4)
    s1 = slice_geometry_layers(g16, 4, 8)
    assert s0.host_tables
    assert s1.host_tables
    assert host_table_hbm_fraction(
        s0.host_tables[0], 0, "first", num_layers=4
    ) == pytest.approx(0.25)
    assert host_table_hbm_fraction(s1.host_tables[0], 0, "first", num_layers=4) == 0.0


def test_cli_rejects_draft_kv_dtype_without_draft() -> None:
    """Check CLI exits 2 when --draft-kv-dtype is passed for a model without draft."""
    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    cli_usage_exit = 2
    for subcmd in (
        ["inspect", "--config", cfg, "--draft-kv-dtype", "bf16"],
        [
            "solve",
            "--config",
            cfg,
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "4",
            "--draft-kv-dtype",
            "bf16",
        ],
    ):
        try:
            rc = cli.main(subcmd)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        assert rc == cli_usage_exit


def test_html_header_displays_draft_kv_when_configured() -> None:
    """Check visible HTML header renders draft_kv provenance when configured."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g_draft = replace(
        bundle.geometry,
        draft=DraftSpec(
            kind="dspark",
            num_layers=4,
            layer_kind="full_attention",
            sliding_window=0,
            dense_inter=4096,
            draft_kv_dtype="bf16",
        ),
    )
    dtypes_draft = replace(bundle.dtypes, draft_kv_dtype="bf16", draft_kv_source="flag")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "d16-draft-kv", isl=4096, osl=256, accept_len=3.0, concurrencies=(16,)
    )
    plan = rf.solve_serving_plan(
        g_draft,
        dtypes_draft,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    payload = rf.build_solve_payload(plan, chip=chip, dtypes=dtypes_draft)
    html = rf.render_html(payload)
    visible = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
    assert "draft_kv=bf16 (2B, flag)" in visible


def test_moe_quant_algo_validation_and_role_override_pricing() -> None:
    """Verify moe_quant_algo/format fail closed and price overrides."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    for bad_algo in ("TOTALLY_BOGUS", "INT4_AWQ", "W4A16"):
        cfg_bad = dict(base_cfg)
        qcfg = dict(cfg_bad["quantization_config"])
        qcfg["moe_quant_algo"] = bad_algo
        cfg_bad["quantization_config"] = qcfg
        audit = rf.audit_hf_config(cfg_bad)
        assert audit.onboarding_tier != "tier0_ready"
        with pytest.raises((ValueError, rf.UnsupportedArchitectureError)):
            rf.dtypes_from_hf_config(cfg_bad)

    # fp8_block + moe_quant_algo=BF16 prices experts at 2.0 B (not 1.0002 B).
    cfg_bf16 = dict(base_cfg)
    qcfg_bf16 = dict(cfg_bf16["quantization_config"])
    qcfg_bf16["moe_quant_algo"] = "BF16"
    cfg_bf16["quantization_config"] = qcfg_bf16
    dt_bf16 = rf.dtypes_from_hf_config(cfg_bf16)
    assert dt_bf16.w_expert == pytest.approx(BF16_BYTES)
    assert dt_bf16.w_expert_dtype == "bfloat16"

    # modelopt NVFP4 + moe_quant_algo=FP8 prices experts at 1.0 B (not NVFP4 0.5625 B).
    cfg_nv = dict(load_locked_config("glm_5_2_nvfp4.json"))
    qcfg_nv = dict(cfg_nv["quantization_config"])
    qcfg_nv["moe_quant_algo"] = "FP8"
    cfg_nv["quantization_config"] = qcfg_nv
    dt_nv = rf.dtypes_from_hf_config(cfg_nv)
    assert dt_nv.w_expert == pytest.approx(FP8_BYTES)
    assert dt_nv.w_expert_dtype == "fp8"

    # S-N2: contradictory moe_quant_algo + moe_quant_format fails closed.
    cfg_contra = dict(base_cfg)
    cfg_contra["quantization_config"] = {
        "quant_method": "mxfp8",
        "moe_quant_algo": "FP8",
        "moe_quant_format": "nvfp4-pack-quantized",
    }
    assert rf.audit_hf_config(cfg_contra).onboarding_tier != "tier0_ready"
    with pytest.raises(ValueError, match="Contradictory"):
        rf.dtypes_from_hf_config(cfg_contra)


def test_csa2_trunk_swa_score_flops_scale_with_sliding_window() -> None:
    """Verify CSA2 trunk attention charges SWA score FLOPs in decode and prefill."""
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    g_sw128 = replace(_base_csa2_geometry(), sliding_window=128)
    g_sw2048 = replace(g_sw128, sliding_window=2048)

    for shape in (
        rf.StepShape(batch=8, rows_per_seq=1, context=16384),
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192),
    ):
        m_small = {
            m.name: m for m in modules.pass_costs(g_sw128, par, shape, dt, chip=chip)
        }["mla"]
        m_large = {
            m.name: m for m in modules.pass_costs(g_sw2048, par, shape, dt, chip=chip)
        }["mla"]
        assert m_large.bf16_flops > m_small.bf16_flops
        assert m_large.strict_fp8_flops > m_small.strict_fp8_flops


def test_step_floor_ced_pp_parity_and_short_prefill_noop() -> None:
    """Verify step_floor(pp>1, ced) matches stage floor and P<=sw equals full."""
    chip = rf.CHIPS["tpu7x"]
    geom = replace(
        _base_csa2_geometry(),
        num_layers=8,
        layer_types=("full_attention",) * 8,
        ffn_kinds=("moe",) * 8,
        n_moe_layers=8,
        n_dense_layers=0,
        sliding_window=128,
        sparse_attn=SparseAttnSpec(
            kind="csa2",
            kv_source_layer_ids=(0, 2, 4),
            index_source_layer_ids=(0, 2, 4, 6),
            ced_boundary=4,
            swa_bytes_per_tok=128.0,
        ),
    )
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    opts = rf.FloorOptions(dtypes=dt)
    for pp in (2, 4):
        par = rf.Parallel(tp=4, pp=pp, ep=4, moe="ep")
        # 1. Active CED (P > sw): step_floor must match balanced scale_pp_stage_floor.
        long_shape = rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=8192, execution="ced"
        )
        sf_direct = step.step_floor(geom, chip, par, long_shape, opts)
        part = (geom.num_layers // pp,) * pp
        sf_stage = rf.scale_pp_stage_floor(
            geom, chip, par, (long_shape, opts), part, reduce="max"
        )
        assert sf_direct.hard_floor_s == pytest.approx(sf_stage.hard_floor_s, rel=1e-6)
        assert sf_direct.coll_bound_s == pytest.approx(sf_stage.coll_bound_s, rel=1e-6)

        # S-N1: direct pass_costs(pp>1, ced) picks the exact bottleneck stage.
        stress_par = rf.Parallel(tp=8, pp=4, pcp=2, ep=8, moe="ep")
        stress_shape = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=1000,
            prefix_hit_rate=0.9,
            execution="ced",
        )
        pc_mods = modules.pass_costs(geom, stress_par, stress_shape, dt, chip=chip)
        pc_fl = step.combine_modules(pc_mods, chip, parallel=stress_par)
        st_fl = rf.scale_pp_stage_floor(
            geom, chip, stress_par, (stress_shape, opts), (2, 2, 2, 2), reduce="max"
        )
        assert pc_fl.hard_floor_s == pytest.approx(st_fl.hard_floor_s, rel=1e-6)

        # 2. No-op CED (P <= sw): must match execution="full" identically.
        short_ced = rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=64, execution="ced"
        )
        short_full = replace(short_ced, execution="full")
        assert step.step_floor(geom, chip, par, short_ced, opts).hard_floor_s == (
            pytest.approx(
                step.step_floor(geom, chip, par, short_full, opts).hard_floor_s,
                rel=1e-9,
            )
        )


def test_draft_kv_provenance_visible_for_draft_config_and_arch_default() -> None:
    """Verify draft_config and arch_default draft_kv_dtype surface in CLI/JSON/HTML."""
    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    draft_cfg = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
    }
    geom_arch = rf.from_hf_config(qwen_cfg, draft_config=draft_cfg)
    parser = cli.build_parser()
    args_kv = parser.parse_args(
        ["solve", "--config", "dummy.json", "--kv-dtype", "bf16"]
    )
    dt_arch = cli.resolve_dtypes_from_args(
        args_kv, qwen_cfg, geometry=geom_arch, draft_config=draft_cfg
    )
    assert dt_arch.draft_kv_dtype == "fp8"
    assert dt_arch.draft_kv_source == "arch_default"

    draft_cfg_explicit = {**draft_cfg, "draft_kv_dtype": "bf16"}
    geom_cfg = rf.from_hf_config(qwen_cfg, draft_config=draft_cfg_explicit)
    dt_cfg = cli.resolve_dtypes_from_args(
        args_kv, qwen_cfg, geometry=geom_cfg, draft_config=draft_cfg_explicit
    )
    assert dt_cfg.draft_kv_dtype == "bf16"
    assert dt_cfg.draft_kv_source == "draft_config"
    # Non-flag draft_kv sources must not inject --draft-kv-dtype into supplied_values.
    plan = rf.solve_serving_plan(
        geom_arch,
        dt_arch,
        rf.CHIPS["tpu7x"],
        make_scenario("s1-arch", isl=2048, osl=128, accept_len=3.0, concurrencies=(8,)),
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    payload = rf.build_solve_payload(plan, chip=rf.CHIPS["tpu7x"], dtypes=dt_arch)
    supplied_flags = {e["flag"] for e in payload["provenance"]["supplied_values"]}
    assert "--draft-kv-dtype" not in supplied_flags
    html = rf.render_html(payload)
    visible = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
    assert "draft_kv=fp8 (1B, arch_default)" in visible


def test_noop_main_weight_flag_repricing_draft_records_diff_and_supplied() -> None:
    """Verify a flag matching main weights but overriding draft records provenance."""
    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    draft_cfg = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 1,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "quantization_config": {"quant_method": "fp8"},
    }
    # Keep main dense bf16 while draft is fp8, then pass --weight-dtype bf16.
    bf16_main = dict(qwen_cfg)
    bf16_main.pop("quantization_config", None)
    if isinstance(bf16_main.get("text_config"), dict):
        tc = dict(bf16_main["text_config"])
        tc.pop("quantization_config", None)
        bf16_main["text_config"] = tc
    parser = cli.build_parser()
    args = parser.parse_args(
        ["solve", "--config", "dummy.json", "--weight-dtype", "bf16"]
    )
    dt = cli.resolve_dtypes_from_args(args, bf16_main, draft_config=draft_cfg)
    assert dt.w_dense_source == "flag"
    assert any(d.field == "w_mtp_dense_dtype" for d in dt.hf_config_diffs)


def test_prefill_draft_warns_when_spec_k_is_zero() -> None:
    """Verify solve_serving_plan emits PREFILL_DRAFT_NO_SPEC when spec_k == 0."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g_draft = replace(
        bundle.geometry,
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="full_attention",
            dense_inter=4096,
        ),
    )
    scen_no_spec = replace(
        make_scenario(
            "s5-nospec", isl=2048, osl=128, accept_len=1.0, concurrencies=(8,)
        ),
        prefill_draft=True,
    )
    plan_no_spec = rf.solve_serving_plan(
        g_draft,
        bundle.dtypes,
        rf.CHIPS["tpu7x"],
        scen_no_spec,
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    assert any("PREFILL_DRAFT_NO_SPEC" in w for w in plan_no_spec.warnings)

    scen_spec = replace(scen_no_spec, accept_len=3.0)
    plan_spec = rf.solve_serving_plan(
        g_draft,
        bundle.dtypes,
        rf.CHIPS["tpu7x"],
        scen_spec,
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    assert not any("PREFILL_DRAFT_NO_SPEC" in w for w in plan_spec.warnings)


def test_merge_stage_floors_sum_reports_pcie_binding() -> None:
    """Verify _merge_stage_floors(reduce='sum') reports 'pcie' when PCIe dominates."""
    s0 = rf.StepFloor(
        modules=(),
        hbm_s=0.001,
        matmul_s=0.001,
        vector_s=0.0005,
        ici_s=0.0,
        chain_s=0.0,
        latency_assumed_s=0.0,
        hbm_bound_s=0.001,
        matmul_bound_s=0.001,
        vector_bound_s=0.0005,
        coll_bound_s=0.0,
        hard_floor_s=0.05,
        envelope_floor_s=0.05,
        serial_estimate_s=0.0525,
        binding="pcie",
        pcie_s=0.05,
    )
    s1 = replace(
        s0, hard_floor_s=0.001, envelope_floor_s=0.001, binding="hbm", pcie_s=0.0
    )
    merged = _merge_stage_floors((s0, s1), reduce="sum")
    assert merged.pcie_s == pytest.approx(0.05)
    assert merged.binding == "pcie"


def test_validation_guards_seq_kv_layout_host_tables_draft_and_aliases() -> None:
    """Verify S7/S8/S9/S10a/N1 validation guards fail closed cleanly."""
    # S7: SeqKvLayout rejects invalid host_table_residency.
    bad_residency: Any = "all"
    with pytest.raises(ValueError, match="host_table_residency"):
        rf.SeqKvLayout(seqs_per_dp=1, context=1024, host_table_residency=bad_residency)

    # S8: ModelGeometry rejects out-of-range and duplicate HostTableSpec.layer_ids.
    base = _base_msa_geometry()
    with pytest.raises(ValueError, match="out of range"):
        replace(
            base,
            host_tables=(
                HostTableSpec(name="bad_oob", layer_ids=(99,), elem_count=1024),
            ),
        )
    with pytest.raises(ValueError, match="Duplicate"):
        replace(
            base,
            host_tables=(
                HostTableSpec(name="bad_dup", layer_ids=(1, 1), elem_count=1024),
            ),
        )

    # S9: DraftSpec rejects num_layers=0.
    with pytest.raises(ValueError, match="num_layers"):
        DraftSpec(kind="dspark", num_layers=0, layer_kind="full_attention")

    # S10a: conflicting dense_intermediate_size vs intermediate_size fails when
    # moe_intermediate_size is also set.
    glm_cfg = dict(load_locked_config("glm_5_2_fp8.json"))
    glm_cfg["dense_intermediate_size"] = 1234
    with pytest.raises(ValueError, match="Conflicting"):
        rf.from_hf_config(glm_cfg)

    # N1: --assumptions validates geometry flags when --config is supplied.
    glm_path = str(FIXTURES_DIR / "glm_5_2_fp8.json")
    rc = cli.main(
        ["solve", "--assumptions", "--config", glm_path, "--draft-kv-dtype", "fp8"]
    )
    cli_usage_exit = 2
    assert rc == cli_usage_exit


def test_fail_closed_primitive_allowlist_blocks_unlisted_family_keys() -> None:
    """Verify B1: disallowed primitive keys fail closed on GLM and Qwen3.5."""
    glm_base = load_locked_config("glm_5_2_fp8.json")
    qwen_base = load_locked_config("qwen3_5_397b_fp8.json")
    mutations: tuple[tuple[dict[str, object], dict[str, object]], ...] = (
        (
            glm_base,
            {
                "sparse_attention_config": {
                    "use_sparse_attention": True,
                    "sparse_block_size": 64,
                    "sparse_topk_blocks": 8,
                    "sparse_num_index_heads": 4,
                    "sparse_index_dim": 128,
                }
            },
        ),
        (glm_base, {"indexer_budget": 2048}),
        (glm_base, {"engram_layer_ids": [1], "engram_num_embeddings": [1024]}),
        (
            glm_base,
            {
                "dspark_block_size": 5,
                "dspark_n_routed_experts": 16,
                "dspark_num_experts_per_tok": 2,
            },
        ),
        (
            qwen_base,
            {"ngram_size": 3, "heads_per_ngram": 4, "ngram_vocab_size_base": 1000},
        ),
        (qwen_base, {"mtp": {"layer_types": ["full_attention"]}}),
    )
    for base, extra in mutations:
        mut = dict(base)
        if "text_config" in mut and isinstance(mut["text_config"], dict):
            tc = dict(mut["text_config"])
            tc.update(extra)
            mut["text_config"] = tc
        else:
            mut.update(extra)
        audit = rf.audit_hf_config(mut)
        assert audit.onboarding_tier != "tier0_ready"
        with pytest.raises(rf.UnsupportedArchitectureError):
            rf.from_hf_config(mut)


_RED_CSA2_LAYERS = 40
_RED_CSA2_SW = 128
_RED_CSA2_KV_SOURCES = (9, 19, 29, 39)
_RED_CSA2_IDX_SOURCES = (4, 9, 14, 19, 24, 29, 34, 39)
_RED_PREFILL_LONG = 131072
_RED_TOL = 1e-6
_RED_RATIO_CAP = 1.05
_RED_DRAFT_DENSE_INTER = 8192
_RED_DRAFT_HEADS = 32
_RED_DRAFT_KV_HEADS = 2
_RED_DRAFT_HEAD_DIM = 64
_RED_DCP_FACTOR = 8.0


def _red_csa2_40_geometry(*, ced_post_only: bool = False) -> rf.ModelGeometry:
    """Build a 40-layer synthetic CSA2 geometry matching DeepSeek-V4.1 structure."""
    sparse = SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=_RED_CSA2_KV_SOURCES,
        index_source_layer_ids=_RED_CSA2_IDX_SOURCES,
        candidate_scan_cap=16384,
        index_record_bytes=_CSA2_IDX_BYTES,
        ced_boundary=0 if ced_post_only else 20,
        ced_post_only=ced_post_only,
        swa_bytes_per_tok=_CSA2_SWA_BYTES,
        o_lora_rank=512,
        o_groups=4,
    )
    return replace(
        _base_csa2_geometry(),
        hidden=4096,
        num_layers=_RED_CSA2_LAYERS,
        layer_types=("csa2",) * _RED_CSA2_LAYERS,
        num_heads=64,
        num_kv_heads=64,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        sliding_window=_RED_CSA2_SW,
        num_experts=128,
        top_k=8,
        moe_inter=1536,
        shared_inter=1536,
        dense_inter=0,
        ffn_kinds=("moe",) * _RED_CSA2_LAYERS,
        n_moe_layers=_RED_CSA2_LAYERS,
        n_dense_layers=0,
        sparse_attn=sparse,
    )


def test_sparse_gqa_and_csa2_cached_prefill_strict_kv_capped() -> None:
    """Verify MSA/QSA/CSA2 cached prefill strict KV uses min(cached, budget)."""
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=8, ep=8, moe="ep")
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    sh_zero = rf.StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=0)
    sh_dec1 = rf.StepShape(batch=1, rows_per_seq=1, context=_RED_PREFILL_LONG)

    msa_geom = _base_msa_geometry()
    assert msa_geom.sparse_attn is not None
    msa_budget = (
        msa_geom.sparse_attn.sparse_topk_blocks
        + msa_geom.sparse_attn.sparse_local_block
    ) * msa_geom.sparse_attn.sparse_block_size
    msa_main_b = float(2 * msa_geom.head_dim) * FP8_BYTES
    msa_idx_b = float(msa_geom.index_head_dim) * FP8_BYTES
    msa_0 = {
        m.name: m
        for m in modules.pass_costs(msa_geom, parallel, sh_zero, dt, chip=chip)
    }["gqa"]
    msa_d = {
        m.name: m
        for m in modules.pass_costs(msa_geom, parallel, sh_dec1, dt, chip=chip)
    }["gqa"]

    csa2_geom = _red_csa2_40_geometry()
    assert csa2_geom.sparse_attn is not None
    csa_latent_b = (
        float(csa2_geom.kv_lora_rank + csa2_geom.qk_rope_head_dim) * FP8_BYTES
    )
    csa_0 = {
        m.name: m
        for m in modules.pass_costs(csa2_geom, parallel, sh_zero, dt, chip=chip)
    }["mla"]
    csa_d = {
        m.name: m
        for m in modules.pass_costs(csa2_geom, parallel, sh_dec1, dt, chip=chip)
    }["mla"]

    qsa_budget = 2048
    qsa_cap = 16384
    qsa_key_b = 128.0
    qsa_sparse = SparseAttnSpec(
        kind="qsa",
        kv_source_layer_ids=(0, 1),
        index_source_layer_ids=(0, 1),
        sparse_block_size=128,
        compressed_key_bytes_per_tok=qsa_key_b,
        candidate_scan_cap=qsa_cap,
    )
    qsa_hybrid = replace(
        _base_msa_geometry(),
        num_layers=4,
        layer_types=("indexed_attention",) * 4,
        qsa_budget=qsa_budget,
        sparse_attn=qsa_sparse,
    )
    qsa_all_sparse = replace(
        qsa_hybrid,
        sparse_attn=replace(qsa_sparse, kv_source_layer_ids=(0, 1, 2, 3)),
    )
    qh_0 = {
        m.name: m
        for m in modules.pass_costs(qsa_hybrid, parallel, sh_zero, dt, chip=chip)
    }["gqa"]
    qs_0 = {
        m.name: m
        for m in modules.pass_costs(qsa_all_sparse, parallel, sh_zero, dt, chip=chip)
    }["gqa"]
    qs_d = {
        m.name: m
        for m in modules.pass_costs(qsa_all_sparse, parallel, sh_dec1, dt, chip=chip)
    }["gqa"]

    for chunk in (1, 128):
        cached = _RED_PREFILL_LONG - chunk
        sh_pre = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=_RED_PREFILL_LONG,
            prefix_hit_rate=1.0 - float(chunk) / float(_RED_PREFILL_LONG),
        )
        # 1. MSA strict cached prefill uses exact min(cached_prefix, budget).
        msa_p = {
            m.name: m
            for m in modules.pass_costs(msa_geom, parallel, sh_pre, dt, chip=chip)
        }["gqa"]
        exp_msa = (
            float(len(msa_geom.sparse_attn.kv_source_layer_ids))
            * float(min(cached, msa_budget) + chunk)
            * msa_main_b
            + float(len(msa_geom.sparse_attn.index_source_layer_ids))
            * float(cached + chunk)
            * msa_idx_b
        )
        assert (msa_p.strict_hbm_bytes - msa_0.strict_hbm_bytes) == pytest.approx(
            exp_msa, rel=_RED_TOL
        )
        if chunk == 1:
            assert (msa_p.strict_hbm_bytes - msa_0.strict_hbm_bytes) <= (
                msa_d.strict_hbm_bytes - msa_0.strict_hbm_bytes
            ) * _RED_RATIO_CAP

        # 2. CSA2 strict cached prefill uses exact min(cached_prefix, index_topk).
        csa_p = {
            m.name: m
            for m in modules.pass_costs(csa2_geom, parallel, sh_pre, dt, chip=chip)
        }["mla"]
        exp_csa = (
            float(len(csa2_geom.sparse_attn.kv_source_layer_ids))
            * float(min(cached, csa2_geom.index_topk) + chunk)
            * csa_latent_b
            + float(csa2_geom.num_layers)
            * float(min(cached, csa2_geom.sliding_window) + chunk)
            * csa2_geom.sparse_attn.swa_bytes_per_tok
            + float(len(csa2_geom.sparse_attn.index_source_layer_ids))
            * float(min(cached, csa2_geom.sparse_attn.candidate_scan_cap) + chunk)
            * csa2_geom.sparse_attn.index_record_bytes
        )
        assert (csa_p.strict_hbm_bytes - csa_0.strict_hbm_bytes) == pytest.approx(
            exp_csa, rel=_RED_TOL
        )
        if chunk == 1:
            assert (csa_p.strict_hbm_bytes - csa_0.strict_hbm_bytes) <= (
                csa_d.strict_hbm_bytes - csa_0.strict_hbm_bytes
            ) * _RED_RATIO_CAP

        # 3. QSA caps sparse layers by min(cached, qsa_budget) and leaves dense full.
        qh_p = {
            m.name: m
            for m in modules.pass_costs(qsa_hybrid, parallel, sh_pre, dt, chip=chip)
        }["gqa"]
        qs_p = {
            m.name: m
            for m in modules.pass_costs(qsa_all_sparse, parallel, sh_pre, dt, chip=chip)
        }["gqa"]
        qsa_idx_exp = 2.0 * float(min(cached, qsa_cap) + chunk) * qsa_key_b
        exp_qs = 4.0 * float(min(cached, qsa_budget) + chunk) * msa_main_b + qsa_idx_exp
        exp_qh = (
            2.0 * float(min(cached, qsa_budget) + chunk) + 2.0 * float(cached + chunk)
        ) * msa_main_b + qsa_idx_exp
        assert (qs_p.strict_hbm_bytes - qs_0.strict_hbm_bytes) == pytest.approx(
            exp_qs, rel=_RED_TOL
        )
        assert (qh_p.strict_hbm_bytes - qh_0.strict_hbm_bytes) == pytest.approx(
            exp_qh, rel=_RED_TOL
        )
        if chunk == 1:
            assert (qs_p.strict_hbm_bytes - qs_0.strict_hbm_bytes) <= (
                qs_d.strict_hbm_bytes - qs_0.strict_hbm_bytes
            ) * _RED_RATIO_CAP
        assert (qh_p.strict_hbm_bytes - qh_0.strict_hbm_bytes) > (
            qs_p.strict_hbm_bytes - qs_0.strict_hbm_bytes
        )


def test_sparse_gqa_indexer_score_flops_dcp_and_strict_heads() -> None:
    """Verify MSA/QSA indexer score FLOPs scale by 1/kv_split and continuous h/tp."""
    chip = rf.CHIPS["tpu7x"]
    geom = _base_msa_geometry()
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=BF16_BYTES, kv_dtype="bf16"
    )
    sh_dec = rf.StepShape(batch=4, rows_per_seq=1, context=32768)
    sh_zero = rf.StepShape(batch=4, rows_per_seq=1, context=1)

    p_dcp1 = rf.Parallel(tp=8, kv_split=1)
    p_dcp8 = rf.Parallel(tp=8, kv_split=8)
    m1 = {m.name: m for m in modules.pass_costs(geom, p_dcp1, sh_dec, dt, chip=chip)}[
        "gqa"
    ]
    m1_z = {
        m.name: m for m in modules.pass_costs(geom, p_dcp1, sh_zero, dt, chip=chip)
    }["gqa"]
    m8 = {m.name: m for m in modules.pass_costs(geom, p_dcp8, sh_dec, dt, chip=chip)}[
        "gqa"
    ]
    m8_z = {
        m.name: m for m in modules.pass_costs(geom, p_dcp8, sh_zero, dt, chip=chip)
    }["gqa"]
    assert (m8.fp8_flops - m8_z.fp8_flops) == pytest.approx(
        (m1.fp8_flops - m1_z.fp8_flops) / _RED_DCP_FACTOR, rel=_RED_TOL
    )
    assert (m8.strict_fp8_flops - m8_z.strict_fp8_flops) == pytest.approx(
        (m1.strict_fp8_flops - m1_z.strict_fp8_flops) / _RED_DCP_FACTOR, rel=_RED_TOL
    )

    p_tp1 = rf.Parallel(tp=1, kv_split=1)
    u1 = {m.name: m for m in modules.pass_costs(geom, p_tp1, sh_dec, dt, chip=chip)}[
        "gqa"
    ]
    u1_z = {m.name: m for m in modules.pass_costs(geom, p_tp1, sh_zero, dt, chip=chip)}[
        "gqa"
    ]
    assert (m1.strict_fp8_flops - m1_z.strict_fp8_flops) == pytest.approx(
        (u1.fp8_flops - u1_z.fp8_flops) / _RED_DCP_FACTOR, rel=_RED_TOL
    )


def test_ced_replay_hit_one_never_exceeds_full() -> None:
    """Verify CED replay never inflates hit=1.0 or fractional uncached unpadded work."""
    chip = rf.CHIPS["tpu7x"]
    geom = _red_csa2_40_geometry()
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    opts = UnpaddedFloorOptions(dtypes=dt, zero_weights=False)

    for hit_rate in (1.0, 0.9999):
        sh_ced = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=8192,
            prefix_hit_rate=hit_rate,
            execution="ced",
        )
        sh_full = replace(sh_ced, execution="full")
        h_ced, m_ced, v_ced, _, p_ced = unpadded_strict_resource_buckets_with_pcie(
            geom, chip, par, sh_ced, opts
        )
        h_full, m_full, v_full, _, p_full = unpadded_strict_resource_buckets_with_pcie(
            geom, chip, par, sh_full, opts
        )
        assert h_ced <= h_full * (1.0 + _RED_TOL)
        assert m_ced <= m_full * (1.0 + _RED_TOL)
        assert v_ced <= v_full * (1.0 + _RED_TOL)
        assert p_ced <= p_full * (1.0 + _RED_TOL)
        replay = _ced_replay_shape(geom, sh_ced, unpadded_linear=True)
        assert isinstance(replay.prefill_tokens, int)


def test_ced_pp_zero_weights_never_exceeds_full() -> None:
    """Verify CED + PP with zero_weights subtracts matching stage weights cleanly."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x4"]
    base_geom = _red_csa2_40_geometry()
    assert base_geom.sparse_attn is not None
    geom = replace(
        base_geom,
        sparse_attn=replace(
            base_geom.sparse_attn,
            kv_source_layer_ids=_RED_CSA2_KV_SOURCES,
            index_source_layer_ids=(0, 1, 2, 3, 4, 5, 6, 7),
        ),
    )
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ep=8, pp=4, moe="ep")
    opts = UnpaddedFloorOptions(dtypes=dt, topology=topo, zero_weights=True)
    stage0 = slice_geometry_layers(geom, 0, _RED_CSA2_LAYERS // 4)
    stage0_opts = replace(opts, include_embed=True, include_lm_head=False)

    for hit_rate in (0.0, 0.5):
        sh_ced = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=512,
            prefix_hit_rate=hit_rate,
            execution="ced",
        )
        sh_full = replace(sh_ced, execution="full")
        h_ced, m_ced, v_ced, _, _ = unpadded_strict_resource_buckets_with_pcie(
            geom, chip, par, sh_ced, opts
        )
        h_full, m_full, v_full, _, _ = unpadded_strict_resource_buckets_with_pcie(
            geom, chip, par, sh_full, opts
        )
        h_s0, m_s0, v_s0, _, _ = unpadded_strict_resource_buckets_with_pcie(
            stage0, chip, replace(par, pp=1), sh_ced, stage0_opts
        )
        assert h_ced == pytest.approx(min(h_s0, h_full), rel=_RED_TOL)
        assert m_ced == pytest.approx(min(m_s0, m_full), rel=_RED_TOL)
        assert v_ced == pytest.approx(min(v_s0, v_full), rel=_RED_TOL)
        assert h_ced <= h_full * (1.0 + _RED_TOL)
        assert m_ced <= m_full * (1.0 + _RED_TOL)
        assert v_ced <= v_full * (1.0 + _RED_TOL)
    # Also verify boundary flags include_embed=False / include_lm_head=False apply.
    no_bound_opts = replace(opts, include_embed=False, include_lm_head=False)
    sh_b = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=512, execution="ced"
    )
    h_nb, m_nb, v_nb, _, _ = unpadded_strict_resource_buckets_with_pcie(
        geom, chip, par, sh_b, no_bound_opts
    )
    h_nb_full, m_nb_full, v_nb_full, _, _ = unpadded_strict_resource_buckets_with_pcie(
        geom, chip, par, replace(sh_b, execution="full"), no_bound_opts
    )
    h_s0_nb, m_s0_nb, v_s0_nb, _, _ = unpadded_strict_resource_buckets_with_pcie(
        stage0, chip, replace(par, pp=1), sh_b, no_bound_opts
    )
    assert h_nb == pytest.approx(min(h_s0_nb, h_nb_full), rel=_RED_TOL)
    assert m_nb == pytest.approx(min(m_s0_nb, m_nb_full), rel=_RED_TOL)
    assert v_nb == pytest.approx(min(v_s0_nb, v_nb_full), rel=_RED_TOL)


def test_csa2_prefix_collectives_pp8_ceil_and_dcp_merge_count() -> None:
    """Verify CSA2 prefix collectives use math.ceil at PP=8 and full DCP merge count."""
    chip = rf.CHIPS["tpu7x"]
    geom = _red_csa2_40_geometry()
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)

    # (a) PP=8 x PCP=2: n_kv_eff = 4 * 5/40 = 0.5 must ceil to 1 (never dropped to 0).
    par_pp8 = rf.Parallel(tp=8, ep=8, pp=8, pcp=2, moe="ep")
    sh_pcp = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=4096, prefix_hit_rate=0.5
    )
    mla_pp8 = {
        m.name: m for m in modules.pass_costs(geom, par_pp8, sh_pcp, dt, chip=chip)
    }["mla"]
    latent_payload = (
        float(4096) * float(geom.kv_lora_rank + geom.qk_rope_head_dim) * FP8_BYTES
    )
    pcp_ag_entries = [
        (coll.payload, cnt)
        for coll, cnt in (mla_pp8.unique_collectives or ())
        if coll.name == "pcp_kv_ag"
    ]
    assert any(
        math.isclose(payload, latent_payload, rel_tol=_RED_TOL) and cnt == 1
        for payload, cnt in pcp_ag_entries
    )

    # (b) DCP=4 cached prefill: emits 40 main-attention merges (not 12 = 4+8).
    par_dcp4 = rf.Parallel(tp=8, ep=8, kv_split=4, kv_merge="ag_rs", moe="ep")
    sh_dcp = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=_RED_PREFILL_LONG,
        prefix_hit_rate=1.0 - 128.0 / float(_RED_PREFILL_LONG),
    )
    mla_dcp = {
        m.name: m for m in modules.pass_costs(geom, par_dcp4, sh_dcp, dt, chip=chip)
    }["mla"]
    counts: dict[str, int] = {}
    for coll, cnt in mla_dcp.unique_collectives or ():
        counts[coll.name] = counts.get(coll.name, 0) + cnt
    assert counts.get("dcp_out_rs", 0) == _RED_CSA2_LAYERS
    assert counts.get("dcp_q_ag", 0) == _RED_CSA2_LAYERS
    assert counts.get("dcp_lse_ag", 0) == _RED_CSA2_LAYERS
    assert counts.get("dcp_kv_ag", 0) == _RED_CSA2_LAYERS


def test_companion_draft_dtypes_clear_w_mtp_and_dense_variants() -> None:
    """Verify companion draft clears w_mtp and prices narrow, wide, and BF16 drafts."""
    q4_cfg = load_locked_config("qwen3_5_397b_nvfp4.json")
    q4_no_mtp_ign = dict(q4_cfg)
    qcfg_no_mtp = dict(q4_cfg["quantization_config"])
    qcfg_no_mtp["ignore"] = [
        p for p in qcfg_no_mtp.get("ignore", []) if "mtp" not in str(p).lower()
    ]
    q4_no_mtp_ign["quantization_config"] = qcfg_no_mtp

    mxfp8_dense_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "quantization_config": {"quant_method": "mxfp8"},
    }
    wide_bf16_qcfg_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "modules_to_not_convert": ["self_attn", "mlp"],
        },
    }
    unquant_bf16_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "torch_dtype": "bfloat16",
    }

    # (a) Main with w_mtp=2.0 + MXFP8 companion draft clears w_mtp cleanly.
    dt_clear = rf.dtypes_from_hf_config(
        q4_cfg, serving_bound=False, draft_config=mxfp8_dense_draft
    )
    mtp_clear = resolve_mtp_dtypes(dt_clear)
    assert dt_clear.w_mtp is None
    assert dt_clear.w_mtp_dtype is None
    assert dt_clear.w_mtp_ffn_dense is None
    assert mtp_clear.w_dense == pytest.approx(MXFP8_BYTES)
    assert mtp_clear.act == "a8"

    # (b) NVFP4 a4 main + narrow MXFP8 dense-only draft sets w_mtp_expert -> a8.
    dt_narrow = rf.dtypes_from_hf_config(
        q4_no_mtp_ign, serving_bound=False, draft_config=mxfp8_dense_draft
    )
    mtp_narrow = resolve_mtp_dtypes(dt_narrow)
    assert dt_narrow.w_mtp_expert == pytest.approx(MXFP8_BYTES)
    assert dt_narrow.w_mtp_expert_dtype == "mxfp8"
    assert mtp_narrow.act == "a8"

    # (c) NVFP4 a4 main + wide BF16 dense-only draft sets w_mtp_expert -> a16.
    dt_wide = rf.dtypes_from_hf_config(
        q4_no_mtp_ign, serving_bound=False, draft_config=wide_bf16_qcfg_draft
    )
    mtp_wide = resolve_mtp_dtypes(dt_wide)
    assert dt_wide.w_mtp_expert == pytest.approx(BF16_BYTES)
    assert dt_wide.w_mtp_expert_dtype == "bfloat16"
    assert mtp_wide.act == "a16"

    # (d) Quantized main + unquantized BF16 draft does not inherit main quantization.
    dt_unquant = rf.dtypes_from_hf_config(
        q4_no_mtp_ign, serving_bound=False, draft_config=unquant_bf16_draft
    )
    mtp_unquant = resolve_mtp_dtypes(dt_unquant)
    assert dt_unquant.w_mtp_dense == pytest.approx(BF16_BYTES)
    assert dt_unquant.w_mtp_expert == pytest.approx(BF16_BYTES)
    assert mtp_unquant.act == "a16"


def test_csa2_swa_decode_strict_dedups_shared_prefix() -> None:
    """Verify CSA2 SWA decode strict HBM deduplicates shared_prefix_tokens."""
    chip = rf.CHIPS["tpu7x"]
    geom = _red_csa2_40_geometry()
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    batch = 16
    sh_no_shared = rf.StepShape(batch=batch, rows_per_seq=1, context=_RED_CSA2_SW)
    sh_shared = replace(sh_no_shared, shared_prefix_tokens=_RED_CSA2_SW)
    m_no = {
        m.name: m for m in modules.pass_costs(geom, par, sh_no_shared, dt, chip=chip)
    }["mla"]
    m_sh = {m.name: m for m in modules.pass_costs(geom, par, sh_shared, dt, chip=chip)}[
        "mla"
    ]
    expected_swa_saving = (
        float((batch - 1) * _RED_CSA2_SW * _RED_CSA2_LAYERS) * _CSA2_SWA_BYTES
    )
    assert (m_no.strict_hbm_bytes - m_sh.strict_hbm_bytes) >= expected_swa_saving


def test_slice_geometry_layers_preserves_mtp_layers_additivity() -> None:
    """Verify slice_geometry_layers keeps final-stage mtp_layers cleanly."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geom = bundle.geometry
    dt = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    par1 = rf.Parallel(tp=8, ep=8, moe="ep")
    layout = rf.SeqKvLayout(seqs_per_dp=4, context=4096, include_mtp_kv=True)
    full_bd = rf.hbm_breakdown_per_core_bytes(geom, dt, par1, layout, chip=chip)
    emb_b, lm_b = _compute_w_head(geom, dt, par1.tp)
    head_dup = emb_b + lm_b

    for pp in (2, 4):
        part = (geom.num_layers // pp,) * pp
        pos = 0
        sum_w = 0.0
        sum_kv = 0.0
        for idx, count in enumerate(part):
            s_geom = slice_geometry_layers(geom, pos, pos + count)
            expected_mtp = geom.mtp_layers if idx == pp - 1 else 0
            assert s_geom.mtp_layers == expected_mtp
            s_bd = rf.hbm_breakdown_per_core_bytes(s_geom, dt, par1, layout, chip=chip)
            sum_w += s_bd.weights
            sum_kv += s_bd.kv
            pos += count
        # Subtract (pp - 1) duplicate embed/lm_head copies from per-stage sums.
        assert (sum_w - float(pp - 1) * head_dup) == pytest.approx(
            full_bd.weights, rel=_RED_TOL
        )
        assert sum_kv == pytest.approx(full_bd.kv, rel=_RED_TOL)

        # Verify pp_stage_per_stage_breakdowns has zero MTP double-counting.
        par_pp = rf.Parallel(tp=8, ep=8, pp=pp, moe="ep")
        stage_bds = pp_stage_per_stage_breakdowns(
            geom,
            dt,
            par_pp,
            (layout.context, layout.seqs_per_dp),
            part,
            options=rf.PpStageOptions(include_mtp_kv=True),
            chip=chip,
        )
        assert sum(bd.weights for bd in stage_bds) == pytest.approx(
            full_bd.weights, rel=_RED_TOL
        )
        assert sum(bd.kv for bd in stage_bds) == pytest.approx(full_bd.kv, rel=_RED_TOL)


def test_companion_draft_sliding_window_zero_and_dense_inter() -> None:
    """Verify DraftSpec sliding_window=0, dense intermediate_size, and head dims."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    main_geom = replace(rf.from_hf_config(base_cfg), sliding_window=_RED_CSA2_SW)

    # (a) Explicit sliding_window=0 stays 0 instead of inheriting main's 128.
    full_draft = DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="full_attention",
        dense_inter=4096,
        sliding_window=0,
    )
    dg_zero = draft_layer_geometry(replace(main_geom, draft=full_draft))
    assert dg_zero.sliding_window == 0

    # (b) Dense companion draft with intermediate_size and no moe_layer_freq reads 8192.
    dense_draft_cfg: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "num_local_experts": 0,
        "intermediate_size": _RED_DRAFT_DENSE_INTER,
        "layer_types": ["full_attention", "full_attention"],
        "sliding_window": 0,
    }
    geom_dense = rf.from_hf_config(base_cfg, draft_config=dense_draft_cfg)
    assert geom_dense.draft is not None
    assert geom_dense.draft.num_experts == 0
    assert geom_dense.draft.dense_inter == _RED_DRAFT_DENSE_INTER
    assert geom_dense.draft.sliding_window == 0

    # (c) Distinct draft head dims apply; mismatched hidden_size fails closed.
    custom_heads_cfg: dict[str, object] = {
        **dense_draft_cfg,
        "num_attention_heads": _RED_DRAFT_HEADS,
        "num_key_value_heads": _RED_DRAFT_KV_HEADS,
        "head_dim": _RED_DRAFT_HEAD_DIM,
    }
    dg_heads = draft_layer_geometry(
        rf.from_hf_config(base_cfg, draft_config=custom_heads_cfg)
    )
    assert dg_heads.num_heads == _RED_DRAFT_HEADS
    assert dg_heads.num_kv_heads == _RED_DRAFT_KV_HEADS
    assert dg_heads.head_dim == _RED_DRAFT_HEAD_DIM

    bad_hidden_cfg = {**dense_draft_cfg, "hidden_size": main_geom.hidden // 2}
    with pytest.raises(ValueError, match="hidden_size"):
        rf.from_hf_config(base_cfg, draft_config=bad_hidden_cfg)


def test_pp_chunk_interval_lb_passes_ced_and_host_table_fields() -> None:
    """Verify _pp_chunk_interval_lower_bound stays <= actual min under CED post-only."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    geom = _red_csa2_40_geometry(ced_post_only=True)
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4, pp=4, ep=4, moe="ep")
    scenario = replace(
        make_scenario("d9-ced", isl=65536, osl=1024, prefix_hit_rate=0.0),
        execution="ced",
        host_table_residency="auto",
    )
    ctx = _solve_ctx_for_test(geom, dt, chip, scenario)
    lo, hi = 16, 32
    lb_ttft, lb_hard, lb_work = _pp_chunk_interval_lower_bound(
        ctx, (topo, par), 0.0, (lo, hi)
    )
    actual_ttfts: list[float] = []
    actual_hards: list[float] = []
    actual_works: list[float] = []
    for n_chunks in range(lo, hi + 1):
        fl = _eval_chunk_step_floor_for_count(ctx, topo, par, (0.0, n_chunks))
        scale = float(n_chunks + par.pp - 1)
        actual_ttfts.append(scale * fl.serial_estimate_s)
        actual_hards.append(scale * fl.hard_floor_s)
        actual_works.append(float(n_chunks) * fl.serial_estimate_s)
    assert lb_ttft <= min(actual_ttfts) * (1.0 + _RED_TOL)
    assert lb_hard <= min(actual_hards) * (1.0 + _RED_TOL)
    assert lb_work <= min(actual_works) * (1.0 + _RED_TOL)


def test_unsorted_host_table_layer_ids_first_residency() -> None:
    """Verify unsorted engram/ple layer_ids keep residency='first' invariant."""
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    identity = ModelIdentity("synthetic", "synthetic", ())

    # (a) Engram layer_ids + paired engram_num_embeddings sort together.
    glm_base = load_locked_config("glm_5_2_fp8.json")
    engram_common = {
        **glm_base,
        "engram_head_dim": 128,
        "engram_n_heads": 4,
        "engram_max_ngram_size": 3,
    }
    g_eng_sorted = _extract_geometry_for_identity(
        {
            **engram_common,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [1000, 2000],
        },
        identity,
    )
    g_eng_unsorted = _extract_geometry_for_identity(
        {
            **engram_common,
            "engram_layer_ids": [14, 1],
            "engram_num_embeddings": [2000, 1000],
        },
        identity,
    )
    w_eng_s = _compute_w_host_tables(
        slice_geometry_layers(g_eng_sorted, 0, 10), dt, par, "first", chip
    )
    w_eng_u = _compute_w_host_tables(
        slice_geometry_layers(g_eng_unsorted, 0, 10), dt, par, "first", chip
    )
    assert w_eng_u == pytest.approx(w_eng_s, rel=_RED_TOL)

    # (b) PLE 1-based layer_ids sort cleanly for residency='first'.
    qwen_base = load_locked_config("qwen3_5_397b_fp8.json")
    qwen_tc = dict(qwen_base["text_config"])
    qwen_tc["per_layer_input_dim"] = 256
    qwen_tc["ngram_size"] = 3
    qwen_tc["heads_per_ngram"] = 4
    qwen_tc["ngram_vocab_size_base"] = 10000
    g_ple_sorted = _extract_geometry_for_identity(
        {**qwen_base, "text_config": {**qwen_tc, "ple_layer_ids": [1, 30]}},
        identity,
    )
    g_ple_unsorted = _extract_geometry_for_identity(
        {**qwen_base, "text_config": {**qwen_tc, "ple_layer_ids": [30, 1]}},
        identity,
    )
    w_ple_s = _compute_w_host_tables(
        slice_geometry_layers(g_ple_sorted, 0, 16), dt, par, "first", chip
    )
    w_ple_u = _compute_w_host_tables(
        slice_geometry_layers(g_ple_unsorted, 0, 16), dt, par, "first", chip
    )
    assert w_ple_u == pytest.approx(w_ple_s, rel=_RED_TOL)


def test_inline_dspark_dense_ffn_and_nested_mtp_layers_validation() -> None:
    """Verify inline DSpark dense FFN and nested mtp.num_hidden_layers validation."""
    identity = ModelIdentity("synthetic", "synthetic", ())
    expected_dense_inter = 8192
    expected_nested_layers = 2

    # 1. Inline DSpark with dense FFN succeeds; missing both experts and dense fails.
    glm_base = load_locked_config("glm_5_2_fp8.json")
    ds_dense_cfg = {
        **glm_base,
        "num_nextn_predict_layers": 1,
        "dspark_block_size": 5,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": expected_dense_inter,
    }
    geom_dense = _extract_geometry_for_identity(ds_dense_cfg, identity)
    assert geom_dense.draft is not None
    assert geom_dense.draft.num_experts == 0
    assert geom_dense.draft.dense_inter == expected_dense_inter

    ds_empty_cfg = {
        **glm_base,
        "num_nextn_predict_layers": 1,
        "dspark_block_size": 5,
    }
    with pytest.raises(ValueError, match="FFN"):
        _extract_geometry_for_identity(ds_empty_cfg, identity)

    # 2. Nested mtp.num_hidden_layers conflicting with top-level raises ValueError.
    qwen_base = load_locked_config("qwen3_5_397b_fp8.json")
    qwen_tc = dict(qwen_base["text_config"])
    qwen_conflict_tc = {
        **qwen_tc,
        "mtp_num_hidden_layers": 1,
        "mtp": {"num_hidden_layers": 3, "layer_types": ["full_attention"]},
    }
    with pytest.raises(ValueError, match="num_hidden_layers"):
        _extract_geometry_for_identity(
            {**qwen_base, "text_config": qwen_conflict_tc}, identity
        )

    # 3. Nested-only mtp.num_hidden_layers sets both draft.num_layers and mtp_layers.
    qwen_nested_tc = {
        k: v
        for k, v in qwen_tc.items()
        if k
        not in (
            "mtp_num_hidden_layers",
            "num_nextn_predict_layers",
            "num_mtp_modules",
        )
    }
    qwen_nested_tc["mtp"] = {
        "num_hidden_layers": expected_nested_layers,
        "layer_types": ["full_attention", "full_attention"],
    }
    geom_nested = _extract_geometry_for_identity(
        {**qwen_base, "text_config": qwen_nested_tc}, identity
    )
    assert geom_nested.draft is not None
    assert geom_nested.draft.num_layers == expected_nested_layers
    assert geom_nested.mtp_layers == expected_nested_layers


def _csa2_host_table_40_geometry() -> rf.ModelGeometry:
    """Build a 40-layer CSA2 geometry with stage-0/14 host tables for PP regression."""
    engram_l1 = HostTableSpec(
        name="engram_l1",
        layer_ids=(1,),
        elem_count=60_000_000_000,
        fixed_elem_bytes=1.03125,
        default_hbm_resident=False,
        shard_axis="dp_local",
        h2d_bytes_per_tok=6336.0,
        h2d_elems_per_tok=6144.0,
        dense_proj_params=157_286_400,
    )
    engram_l14 = HostTableSpec(
        name="engram_l14",
        layer_ids=(14,),
        elem_count=60_000_000_000,
        fixed_elem_bytes=1.03125,
        default_hbm_resident=False,
        shard_axis="dp_local",
        h2d_bytes_per_tok=6336.0,
        h2d_elems_per_tok=6144.0,
        dense_proj_params=157_286_400,
    )
    return replace(_red_csa2_40_geometry(), host_tables=(engram_l1, engram_l14))


def test_pinned_pp_part_matches_default_host_table_and_offload_hbm() -> None:
    """Verify pinned pp_part threads host_table_residency and kv_offload identically."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    geom = _csa2_host_table_40_geometry()
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=4, ranks_per_chip=2, mesh_axes=(2, 2, 1, 1))
    pinned_part = (10, 10, 10, 10)
    hbm_b = float(chip.hbm_bytes)

    def _ctx(scenario: rf.TrafficScenario) -> _SolveContext:
        """Build a disagg solve context for pinned vs default PP checks."""
        eff_isl = math.ceil(scenario.isl * (1.0 - scenario.prefix_hit_rate))
        return _SolveContext(
            geometry=geom,
            dtypes=dtypes,
            chip=chip,
            scenario=scenario,
            mode="disagg",
            max_chips=4,
            max_instances=None,
            hbm_reserve_gb=0.0,
            hbm_limit_b=hbm_b,
            hbm_limit_gb=hbm_b / UNIT_GIGA,
            effective_accept_len=1.0,
            spec_k=0,
            ctx_full=scenario.isl + scenario.osl,
            ctx_mid=scenario.isl + scenario.osl // 2,
            eff_isl=eff_isl,
            n_chunks=1,
            c_max=32,
            shared_prefix_tokens=round(scenario.isl * scenario.prefix_hit_rate),
            collective_latency_s=0.0,
            sort_by="throughput",
        )

    host_sc = replace(
        make_scenario("host", isl=8192, osl=256), host_table_residency="host"
    )
    host_pref = _build_prefill_option(_ctx(host_sc), topo, par, pp_part=pinned_part)
    assert host_pref is not None

    for off_gb, residency in ((0.0, "first"), (64.0, "hbm"), (0.0, "host")):
        sc = replace(
            make_scenario("case", isl=8192, osl=256, kv_offload_gb=off_gb),
            host_table_residency=residency,
        )
        ctx = _ctx(sc)
        pref_def = _build_prefill_option(ctx, topo, par)
        pref_pin = _build_prefill_option(ctx, topo, par, pp_part=pinned_part)
        assert pref_def is not None
        assert pref_pin is not None
        assert pref_pin.hbm_bd.total == pref_def.hbm_bd.total
        assert pref_pin.ttft_ms == pref_def.ttft_ms

        dec_def = _decode_capacity_profile(ctx, par)
        dec_pin = _decode_capacity_profile(ctx, par, pp_part=pinned_part)
        for fld in fields(dec_def):
            assert getattr(dec_pin, fld.name) == getattr(dec_def, fld.name)
        if residency in ("first", "hbm"):
            assert pref_pin.hbm_bd.total > host_pref.hbm_bd.total
            assert dec_pin.hbm_c1 > host_pref.hbm_bd.total


def test_unpadded_ced_pp_host_tables_never_exceeds_full() -> None:
    """Verify unpadded CED <= full across PP/hit/zero_weights and num_layers < pp."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    geom = _csa2_host_table_40_geometry()
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    tol = 1.0 + 1e-9

    for pp in (2, 4, 8):
        par = rf.Parallel(tp=max(1, 8 // pp), pp=pp, ranks_per_chip=2)
        for zero_weights in (False, True):
            opts = UnpaddedFloorOptions(
                dtypes=dtypes, topology=topo, zero_weights=zero_weights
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
                sh_ced = replace(sh_full, execution="ced")
                fh, fm, fv, fload, fp = unpadded_strict_resource_buckets_with_pcie(
                    geom, chip, par, sh_full, opts
                )
                ch, cm, cv, cload, cp = unpadded_strict_resource_buckets_with_pcie(
                    geom, chip, par, sh_ced, opts
                )
                assert ch <= fh * tol + 1e-15
                assert cm <= fm * tol + 1e-15
                assert cv <= fv * tol + 1e-15
                assert cp <= fp * tol + 1e-15
                f_coll = eval_link_subset_bound_s(fload, chip, topo)
                c_coll = eval_link_subset_bound_s(cload, chip, topo)
                assert c_coll <= f_coll * tol + 1e-15

    # Regression for num_layers < pp: last active stage still zeroes lm_head cleanly.
    tiny_geom = slice_geometry_layers(geom, 0, 2)
    assert tiny_geom.sparse_attn is not None
    tiny_geom = replace(
        tiny_geom,
        sparse_attn=replace(tiny_geom.sparse_attn, ced_boundary=0, ced_post_only=True),
    )
    tiny_par = rf.Parallel(tp=2, pp=4, ranks_per_chip=2)
    tiny_shape = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=4096, execution="ced"
    )
    tiny_opts = UnpaddedFloorOptions(
        dtypes=dtypes,
        topology=topo,
        zero_weights=True,
        include_embed=False,
        include_lm_head=True,
    )
    mods_tiny, zero_tiny = _eval_unpadded_modules(
        tiny_geom, chip, tiny_par, tiny_shape, tiny_opts
    )
    assert any(mod.name == "lm_head" for mod in mods_tiny)
    assert "lm_head" in zero_tiny
