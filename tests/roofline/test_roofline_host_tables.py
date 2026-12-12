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
"""Unit tests for host-DRAM embedding tables, PLE offload, and PCIe bounds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import fields, replace
from pathlib import Path
from typing import Literal, cast, get_args

import pytest

from tests.roofline.conftest import (
    load_locked_bundle,
    load_locked_config,
    make_scenario,
)
from vllm_torchtpu import roofline as rf
from vllm_torchtpu.roofline import (
    cli,
    emit,
    geometry,
    memory,
    modules,
    schema,
    serving,
    solver,
    step,
)
from vllm_torchtpu.roofline.collectives import LinkCutLoad
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    CSA2_INDEX_RECORD_BYTES,
    FP8_BYTES,
    FP32_BYTES,
    MXFP4_BYTES,
    UNIT_GIGA,
    UNIT_MILLIS_PER_SECOND,
)
from vllm_torchtpu.roofline.crossover import (
    _build_solve_context_for_crossover,
    _KvLookupOptions,
    _KvPartsLookup,
)
from vllm_torchtpu.roofline.geometry import (
    HostTableResidency,
    HostTableSpec,
    ModelIdentity,
    SparseAttnSpec,
    _extract_geometry_for_identity,
    _ngram_head_vocab_sizes,
    _resolve_engram_host_tables,
    balanced_pp_stage_ranges,
    host_table_hbm_fraction,
    slice_geometry_layers,
)
from vllm_torchtpu.roofline.geometry import (
    _resolve_ple_host_tables as resolve_ple_host_tables,
)
from vllm_torchtpu.roofline.hf_loader import (
    _validate_quant_config_mapping as validate_quant_config_mapping,
)
from vllm_torchtpu.roofline.memory import _compute_w_host_tables
from vllm_torchtpu.roofline.modules import (
    _host_table_h2d_bytes_per_tok as host_table_h2d_bytes_per_tok,
)
from vllm_torchtpu.roofline.partition import (
    _merge_stage_floors,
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
    _eval_pp_bound_decode_cycle,
    _eval_pp_decode_floor_times,
    _mixed_capacity_unit_rate,
    _mixed_capacity_work_bound,
    _pp_chunk_interval_lower_bound,
    _PpDecodeQuery,
    _prefill_unit_capacity_rate,
    _PrefillOption,
    _SolveContext,
)

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RESIDENCIES_BINARY: tuple[HostTableResidency, ...] = ("host", "hbm")
_UNSHARDED_AXIS = cast("Literal['tp', 'dp_local']", "none")
_QSA_COMP_K_BYTES = 128.0
_QSA_FIXED_STATE_BYTES = 524_288.0
_UNIT_BYTE_TOL = 1e-6
_REL_TOL = 1e-6
_UE8M0_128X128_EXPECTED = FP8_BYTES + FP8_BYTES / (128.0 * 128.0)
_UE8M0_SCALE_RATIO = 1.0 / 32.0
_HOST_TABLE_L0_ELEMS = 10_000_000
_HOST_TABLE_L1_ELEMS = 12_000_000
_HOST_TABLE_PROJ_ELEMS = 500_000
_HOST_TABLE_H2D_PER_LAYER = 6336.0
_HOST_TABLE_STATE_BYTES = 184_320.0
_TP_SHARDED_HOST_H2D_BYTES = 1024.0
_TP_SHARDED_HOST_ELEMS = 8_000_000
_LEGACY_BUCKET_COUNT = 4
_SLOW_PCIE_DIVISOR = 100.0
_FAST_PCIE_BW = 1.0e18
_CSA2_SWA_BYTES = 1024.0
_CSA2_40_LAYERS = 40
_CSA2_40_SW = 128
_CSA2_40_KV_SOURCES = (9, 19, 29, 39)
_CSA2_40_IDX_SOURCES = (4, 9, 14, 19, 24, 29, 34, 39)
_RPC1_BATCH = 4
_RPC1_CTX = 128
_TWO = 2.0
_FOUR = 4
_EIGHT = 8
_TP4 = 4
_TP8 = 8
_PP2 = 2
_PP4 = 4
_PP8 = 8
_HALF = 0.5
_CLI_USAGE_EXIT = 2
_MANIFEST_FIXTURES: tuple[str, ...] = tuple(
    entry["fixture"]
    for entry in json.loads(
        (_FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
    )["checkpoints"]
)
_PP_TOPOLOGY_BY_DEGREE: dict[int, str] = {2: "2x2x2", 4: "2x2x4", 8: "2x4x4"}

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
    """Build a compact 4-layer MSA geometry for host-table tests."""
    sparse = SparseAttnSpec(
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
    """Build a 4-layer CSA2 geometry with SWA trunk and O-LoRA."""
    sparse = SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 2, 3),
        candidate_scan_cap=16384,
        index_record_bytes=CSA2_INDEX_RECORD_BYTES,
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


def _csa2_40_host_table_geometry() -> rf.ModelGeometry:
    """Build a 40-layer CSA2 geometry with dp_local host tables on layers 1 and 14."""
    sparse = SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=_CSA2_40_KV_SOURCES,
        index_source_layer_ids=_CSA2_40_IDX_SOURCES,
        candidate_scan_cap=16384,
        index_record_bytes=CSA2_INDEX_RECORD_BYTES,
        ced_boundary=20,
        swa_bytes_per_tok=_CSA2_SWA_BYTES,
        o_lora_rank=512,
        o_groups=4,
    )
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
    return replace(
        _base_csa2_geometry(),
        hidden=4096,
        num_layers=_CSA2_40_LAYERS,
        layer_types=("csa2",) * _CSA2_40_LAYERS,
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
        sliding_window=_CSA2_40_SW,
        num_experts=128,
        top_k=8,
        moe_inter=1536,
        shared_inter=1536,
        dense_inter=0,
        ffn_kinds=("moe",) * _CSA2_40_LAYERS,
        n_moe_layers=_CSA2_40_LAYERS,
        n_dense_layers=0,
        sparse_attn=sparse,
        host_tables=(engram_l1, engram_l14),
    )


def _engram_host_table_pair() -> tuple[HostTableSpec, HostTableSpec]:
    """Return paired dp_local host-table specs for residency and PCIe tests."""
    table_l0 = HostTableSpec(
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
    table_l2 = HostTableSpec(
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
    mode: HostTableResidency,
    expected_offloaded: float,
) -> None:
    """Verify HostTableSpec yields exact 1.0 B/elem conservation across modes."""
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    chip = rf.CHIPS["tpu7x"]
    params = rf.param_counts(geom)
    expected_host_params = float(
        _HOST_TABLE_L0_ELEMS + _HOST_TABLE_L1_ELEMS + _TWO * _HOST_TABLE_PROJ_ELEMS
    )
    assert params.host_tables == pytest.approx(expected_host_params)
    offloaded = sum(
        float(spec.elem_count)
        * (1.0 - host_table_hbm_fraction(spec, idx, mode, num_layers=geom.num_layers))
        for idx, spec in enumerate(geom.host_tables)
    )
    assert offloaded == pytest.approx(expected_offloaded)
    hbm = rf.hbm_breakdown_per_core_bytes(
        geom,
        _UNIT_DTYPES,
        _UNIT_PARALLEL,
        rf.SeqKvLayout(0, 0, host_table_residency=mode),
        chip=chip,
    )
    assert abs((params.total_params - offloaded) - hbm.weights) <= _UNIT_BYTE_TOL


def test_host_table_real_dtype_sharding_and_pcie_bounds() -> None:
    """Verify scale_ratio, dp_local state, and chip-scoped PCIe H2D bounds."""
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES)
    par_dp8 = rf.Parallel(tp=1, dp=_EIGHT)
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
        float(_HOST_TABLE_L0_ELEMS) * (FP8_BYTES + _UE8M0_SCALE_RATIO) / float(_EIGHT)
    )
    assert (hbm_first.weights - hbm_host.weights) == pytest.approx(expected_l0_per_core)
    assert hbm_host.state == pytest.approx(_HOST_TABLE_STATE_BYTES)

    batch_n = 16
    shape_host = rf.StepShape(
        batch=batch_n, rows_per_seq=1, context=1024, host_table_residency="host"
    )
    shape_hbm = rf.StepShape(
        batch=batch_n, rows_per_seq=1, context=1024, host_table_residency="hbm"
    )
    opts = rf.FloorOptions(dtypes=fp8_dtypes)
    floor_host = rf.step_floor(geom, chip, par_dp8, shape_host, opts)
    floor_hbm = rf.step_floor(geom, chip, par_dp8, shape_hbm, opts)
    expected_pcie_s = (
        float(batch_n * chip.cores_per_chip)
        * (_TWO * _HOST_TABLE_H2D_PER_LAYER)
        / chip.pcie_bw
    )
    assert floor_host.pcie_s == pytest.approx(expected_pcie_s)
    assert floor_hbm.pcie_s == 0.0
    assert floor_host.hard_floor_s <= floor_hbm.hard_floor_s
    assert floor_host.hard_floor_s <= floor_host.envelope_floor_s
    assert floor_host.envelope_floor_s <= floor_host.serial_estimate_s

    slow_pcie_chip = replace(chip, pcie_bw=chip.pcie_bw / _SLOW_PCIE_DIVISOR)
    floor_slow = rf.step_floor(geom, slow_pcie_chip, par_dp8, shape_host, opts)
    assert floor_slow.hard_floor_s >= floor_slow.pcie_s
    assert floor_slow.hard_floor_s > floor_host.hard_floor_s
    assert floor_slow.hard_floor_s <= floor_slow.envelope_floor_s
    assert floor_slow.envelope_floor_s <= floor_slow.serial_estimate_s
    assert floor_slow.serial_estimate_s > floor_host.serial_estimate_s


def test_tp_sharded_and_dp_local_host_table_pcie_and_hbm_scaling() -> None:
    """Verify TP-sharded HBM/PCIe scaling and dp_local active_ranks_per_chip bounds."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=BF16_BYTES, lm_head=BF16_BYTES
    )
    parallel_tp2 = rf.Parallel(tp=2, moe="ep", ep=2)
    parallel_tp4 = rf.Parallel(tp=_TP4, moe="ep", ep=_TP4)
    opts = rf.FloorOptions(dtypes=dtypes)
    tp_table = HostTableSpec(
        name="tp_tbl",
        layer_ids=(0,),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=_TP_SHARDED_HOST_H2D_BYTES,
    )
    geom_tp_table = replace(_base_msa_geometry(), host_tables=(tp_table,))
    batch_tp = _EIGHT
    floor_tp2_host = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp2,
        rf.StepShape(batch=batch_tp, context=1024, host_table_residency="host"),
        opts,
    )
    floor_tp4_host = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp4,
        rf.StepShape(batch=batch_tp, context=1024, host_table_residency="host"),
        opts,
    )
    expected_tp2_pcie = (
        float(batch_tp * chip.cores_per_chip)
        * (_TP_SHARDED_HOST_H2D_BYTES / _TWO)
        / chip.pcie_bw
    )
    assert floor_tp2_host.pcie_s == pytest.approx(expected_tp2_pcie)
    assert floor_tp2_host.pcie_s == pytest.approx(_TWO * floor_tp4_host.pcie_s)

    floor_tp2_hbm = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp2,
        rf.StepShape(batch=batch_tp, context=1024, host_table_residency="hbm"),
        opts,
    )
    floor_tp4_hbm = rf.step_floor(
        geom_tp_table,
        chip,
        parallel_tp4,
        rf.StepShape(batch=batch_tp, context=1024, host_table_residency="hbm"),
        opts,
    )
    mod_tp2_hbm = next(
        m for m in floor_tp2_hbm.modules if m.name == f"host_table_{tp_table.name}"
    )
    mod_tp4_hbm = next(
        m for m in floor_tp4_hbm.modules if m.name == f"host_table_{tp_table.name}"
    )
    assert mod_tp2_hbm.hbm_bytes == pytest.approx(
        float(batch_tp) * (_TP_SHARDED_HOST_H2D_BYTES / _TWO)
    )
    assert mod_tp2_hbm.hbm_bytes == pytest.approx(_TWO * mod_tp4_hbm.hbm_bytes)

    geom_40 = _csa2_40_host_table_geometry()
    dt_40 = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    total_h2d_per_tok = sum(spec.h2d_bytes_per_tok for spec in geom_40.host_tables)
    expected_chip_pcie = float(_RPC1_BATCH) * total_h2d_per_tok / chip.pcie_bw

    def _sum_host_pcie(
        g: rf.ModelGeometry, par: rf.Parallel, sh: rf.StepShape
    ) -> float:
        """Sum PCIe H2D time across host_table_* modules."""
        return sum(
            m.pcie_h2d_s
            for m in modules.pass_costs(g, par, sh, dt_40, chip=chip)
            if m.name.startswith("host_table_")
        )

    for residency in ("host", "auto"):
        sh = rf.StepShape(
            batch=_RPC1_BATCH,
            rows_per_seq=1,
            context=_RPC1_CTX,
            host_table_residency=residency,
        )
        assert _sum_host_pcie(
            geom_40, rf.Parallel(tp=_TP4, ranks_per_chip=1), sh
        ) == pytest.approx(expected_chip_pcie)
        assert _sum_host_pcie(
            geom_40, rf.Parallel(tp=_TP4, ranks_per_chip=chip.cores_per_chip), sh
        ) == pytest.approx(expected_chip_pcie)
        assert _sum_host_pcie(
            geom_40, rf.Parallel(tp=1, ranks_per_chip=1), sh
        ) == pytest.approx(expected_chip_pcie)
        assert _sum_host_pcie(
            geom_40, rf.Parallel(tp=1, ranks_per_chip=chip.cores_per_chip), sh
        ) == pytest.approx(_TWO * expected_chip_pcie)

        geom_tp_tables = replace(
            geom_40,
            host_tables=tuple(replace(t, shard_axis="tp") for t in geom_40.host_tables),
        )
        tp_tbl_r1 = _sum_host_pcie(
            geom_tp_tables, rf.Parallel(tp=_TP4, ranks_per_chip=1), sh
        )
        tp_tbl_r2 = _sum_host_pcie(
            geom_tp_tables, rf.Parallel(tp=_TP4, ranks_per_chip=chip.cores_per_chip), sh
        )
        assert tp_tbl_r1 == pytest.approx(_HALF * tp_tbl_r2)


@pytest.mark.parametrize(
    ("shard_axis", "residency"),
    list(itertools.product(("tp", "dp_local"), ("host", "first", "hbm"))),
)
def test_host_table_dp_local_vs_tp_chip_pcie_equivalence(
    shard_axis: Literal["tp", "dp_local"],
    residency: HostTableResidency,
) -> None:
    """Verify dp_local PCIe H2D matches chip token count without 2x inflation."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, w_aux=FP8_BYTES)
    batch_base = _EIGHT
    h2d_per_tok = 12_672.0
    tbl = HostTableSpec(
        name="engram_test",
        layer_ids=(0, 1),
        elem_count=1_000_000,
        h2d_bytes_per_tok=h2d_per_tok,
        shard_axis=shard_axis,
        default_hbm_resident=False,
    )
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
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
    assert pcie_tp2 == pytest.approx(pcie_dp2)
    if residency == "hbm":
        assert pcie_tp2 == 0.0
    else:
        offload_scale = _HALF if residency == "first" else 1.0
        expected = offload_scale * float(batch_base) * h2d_per_tok / chip.pcie_bw
        assert pcie_tp2 == pytest.approx(expected)


def test_pp_disjoint_single_layer_host_tables_do_not_stack() -> None:
    """Verify distinct single-layer host tables distribute cleanly across PP stages."""
    chip = rf.CHIPS["tpu7x"]
    geom = replace(_base_msa_geometry(), host_tables=_engram_host_table_pair())
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES)
    par_pp2 = rf.Parallel(tp=1, pp=_PP2)
    base_geom = replace(geom, host_tables=())
    stage0 = stage_slice_geometry(geom, 0, _PP2)
    stage1 = stage_slice_geometry(geom, _PP2, _FOUR)
    base_s0 = stage_slice_geometry(base_geom, 0, _PP2)
    base_s1 = stage_slice_geometry(base_geom, _PP2, _FOUR)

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

    batch_n = 16
    step_host = rf.StepShape(
        batch=batch_n, rows_per_seq=1, context=1024, host_table_residency="host"
    )
    fl_pp2 = rf.step_floor(
        geom, chip, par_pp2, step_host, rf.FloorOptions(dtypes=dtypes)
    )
    single_table_pcie = (
        float(batch_n * chip.cores_per_chip) * _HOST_TABLE_H2D_PER_LAYER / chip.pcie_bw
    )
    assert fl_pp2.pcie_s == pytest.approx(single_table_pcie)
    assert fl_pp2.hard_floor_s >= fl_pp2.pcie_s

    bd_s0_full = rf.hbm_breakdown_per_core_bytes(
        stage0,
        dtypes,
        rf.Parallel(tp=_EIGHT, pp=1),
        rf.SeqKvLayout(1, 512, host_table_residency="hbm"),
        chip=chip,
    )
    bd_s1_full = rf.hbm_breakdown_per_core_bytes(
        stage1,
        dtypes,
        rf.Parallel(tp=_EIGHT, pp=1),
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
            compute_crossovers=False,
        ),
    )
    assert any(cand.decode_pool.pp >= _PP2 for cand in plan.candidates)


def test_multilayer_and_stage_sliced_host_table_pp_conservation() -> None:
    """Verify multi-layer and disjoint host tables preserve PP stage budgets."""
    chip = rf.CHIPS["tpu7x"]
    table_two_layers = HostTableSpec(
        name="shared_tbl",
        layer_ids=(0, _PP2),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=65_536.0,
        resident_on_first=None,
    )
    base_geom = replace(_base_msa_geometry(), host_tables=())
    tbl_geom = replace(base_geom, host_tables=(table_two_layers,))
    par_pp2 = rf.Parallel(tp=1, pp=_PP2)
    pp_opts = rf.PpStageOptions(host_table_residency="first")

    base_part, base_peak, base_last, base_ok = rf.pp_stage_breakdowns(
        base_geom, _UNIT_DTYPES, par_pp2, workload=(0, 0), options=pp_opts, chip=chip
    )
    tbl_part, tbl_peak, tbl_last, tbl_ok = rf.pp_stage_breakdowns(
        tbl_geom, _UNIT_DTYPES, par_pp2, workload=(0, 0), options=pp_opts, chip=chip
    )
    assert base_ok
    assert tbl_ok
    assert base_part == (_PP2, _PP2)
    assert tbl_part == (_PP2, _PP2)
    half_table_bytes = float(_TP_SHARDED_HOST_ELEMS) * _HALF
    assert (tbl_peak.weights - base_peak.weights) == pytest.approx(half_table_bytes)
    assert tbl_last == pytest.approx(base_last)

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

    step_shape = rf.StepShape(batch=_FOUR, context=128, host_table_residency="first")
    unif_mods = rf.pass_costs(tbl_geom, par_pp2, step_shape, _UNIT_DTYPES, chip=chip)
    stage0_mods = rf.pass_costs(
        stage_slice_geometry(tbl_geom, 0, _PP2),
        rf.Parallel(tp=1, pp=1),
        step_shape,
        _UNIT_DTYPES,
        chip=chip,
    )
    stage1_mods = rf.pass_costs(
        stage_slice_geometry(tbl_geom, _PP2, tbl_geom.num_layers),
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

    fast_unif_mods = rf.pass_costs(
        tbl_geom,
        par_pp2,
        step_shape,
        _UNIT_DTYPES,
        chip=replace(chip, pcie_bw=_FAST_PCIE_BW),
    )
    fast_unif_tbl = next(m for m in fast_unif_mods if m.name == "host_table_shared_tbl")
    assert fast_unif_tbl.hbm_bytes == pytest.approx(stage0_tbl.hbm_bytes)


def test_global_and_rebasing_host_table_pp_conservation() -> None:
    """Verify global layer_ids=(), disjoint stage PCIe, and stage rebasing."""
    chip = rf.CHIPS["tpu7x"]
    global_tbl = HostTableSpec(
        name="global_tbl",
        layer_ids=(),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
    )
    base_geom = replace(_base_msa_geometry(), host_tables=())
    tbl_geom = replace(base_geom, host_tables=(global_tbl,))
    par_pp1 = rf.Parallel(tp=1, pp=1)
    par_pp2 = rf.Parallel(tp=1, pp=_PP2)
    head_bytes = float(_TWO * tbl_geom.vocab * tbl_geom.hidden) * _UNIT_DTYPES.lm_head

    s0 = stage_slice_geometry(tbl_geom, 0, _PP2)
    s1 = stage_slice_geometry(tbl_geom, _PP2, _FOUR)
    assert s0.host_tables[0].elem_count + s1.host_tables[0].elem_count == (
        _TP_SHARDED_HOST_ELEMS
    )

    for mode, expected_peak_tbl in (
        ("auto", 0.0),
        ("host", 0.0),
        ("hbm", _HALF * float(_TP_SHARDED_HOST_ELEMS)),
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
        assert part == (_PP2, _PP2)
        assert (peak.weights - base_peak.weights) == pytest.approx(expected_peak_tbl)
        assert (peak.weights + last_tot) == pytest.approx(full_bd.weights)

    # Check single-stage host_table_hbm_fraction for layer_ids=() under first.
    ht_all = HostTableSpec(
        name="all_layer_tbl",
        elem_count=40_000_000_000,
        h2d_bytes_per_tok=8192.0,
        layer_ids=(),
        default_hbm_resident=False,
    )
    assert host_table_hbm_fraction(ht_all, 0, "first", num_layers=16) == pytest.approx(
        1.0 / 16.0
    )
    assert host_table_hbm_fraction(ht_all, 1, "first", num_layers=16) == 0.0
    qwen_g16 = replace(
        slice_geometry_layers(
            load_locked_bundle("qwen3_5_397b_fp8.json").geometry, 0, 16
        ),
        host_tables=(ht_all,),
    )
    qwen_s0 = slice_geometry_layers(qwen_g16, 0, _FOUR)
    qwen_s1 = slice_geometry_layers(qwen_g16, _FOUR, _EIGHT)
    assert qwen_s0.host_tables
    assert qwen_s1.host_tables
    assert host_table_hbm_fraction(
        qwen_s0.host_tables[0], 0, "first", num_layers=_FOUR
    ) == pytest.approx(0.25)
    assert (
        host_table_hbm_fraction(qwen_s1.host_tables[0], 0, "first", num_layers=_FOUR)
        == 0.0
    )

    # Disjoint CSA2 + sparse host tables preserve weight, KV, and state across stages.
    table_l0 = HostTableSpec(
        name="t0",
        layer_ids=(0,),
        elem_count=4_000_000,
        default_hbm_resident=False,
        shard_axis="tp",
        state_bytes_per_req=4096.0,
    )
    table_l3 = HostTableSpec(
        name="t3",
        layer_ids=(3,),
        elem_count=6_000_000,
        default_hbm_resident=False,
        shard_axis="tp",
        state_bytes_per_req=8192.0,
    )
    csa_geom = replace(_base_csa2_geometry(), host_tables=(table_l0, table_l3))
    csa_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    csa_par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    csa_s0 = stage_slice_geometry(csa_geom, 0, _PP2)
    csa_s1 = stage_slice_geometry(csa_geom, _PP2, _FOUR)
    assert [tbl.layer_ids for tbl in csa_s0.host_tables] == [(0,)]
    assert [tbl.layer_ids for tbl in csa_s1.host_tables] == [(1,)]
    csa_head = (
        float(_TWO * csa_geom.vocab * csa_geom.hidden)
        * csa_dt.lm_head
        / float(csa_par.tp)
    )
    for mode in ("auto", "hbm", "host", "first"):
        layout = rf.SeqKvLayout(2, 1024, host_table_residency=mode)
        full_bd = rf.hbm_breakdown_per_core_bytes(
            csa_geom, csa_dt, csa_par, layout, chip=chip
        )
        bd0 = rf.hbm_breakdown_per_core_bytes(
            csa_s0, csa_dt, csa_par, layout, chip=chip
        )
        bd1 = rf.hbm_breakdown_per_core_bytes(
            csa_s1, csa_dt, csa_par, layout, chip=chip
        )
        assert (bd0.weights + bd1.weights - csa_head) == pytest.approx(full_bd.weights)
        assert (bd0.kv + bd1.kv) == pytest.approx(full_bd.kv)
        assert (bd0.state + bd1.state) == pytest.approx(full_bd.state)


def test_pp_disjoint_stage_pcie_and_direct_first_residency_parity() -> None:
    """Verify PP>1 preserves disjoint stage PCIe and matches sliced stages."""
    chip = rf.CHIPS["tpu7x"]
    stage0_heavy_hbm = HostTableSpec(
        name="heavy_hbm",
        layer_ids=(0,),
        elem_count=100_000_000,
        h2d_bytes_per_tok=0.0,
        state_bytes_per_req=0.0,
        dense_proj_params=20_000_000,
        shard_axis=_UNSHARDED_AXIS,
        default_hbm_resident=True,
    )
    stage1_pcie = HostTableSpec(
        name="offload_tbl",
        layer_ids=(3,),
        elem_count=100_000,
        h2d_bytes_per_tok=1024.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis=_UNSHARDED_AXIS,
        default_hbm_resident=False,
    )
    geom_disjoint = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        host_tables=(stage0_heavy_hbm, stage1_pcie),
    )
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES)
    par_pp2_tp4 = rf.Parallel(tp=_TP4, pp=_PP2)
    shape_auto = rf.StepShape(batch=_EIGHT, context=128, host_table_residency="auto")
    fl = step.step_floor(
        geom_disjoint, chip, par_pp2_tp4, shape_auto, step.FloorOptions(dtypes=dtypes)
    )
    expected_pcie = (
        float(_EIGHT * chip.cores_per_chip)
        * stage1_pcie.h2d_bytes_per_tok
        / chip.pcie_bw
    )
    assert fl.pcie_s == pytest.approx(expected_pcie)

    # Direct pass_costs with pp>1 and first residency matches sliced stage costs.
    shared_table = HostTableSpec(
        name="engram",
        layer_ids=(0, _PP2),
        elem_count=100_000,
        h2d_bytes_per_tok=8192.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis=_UNSHARDED_AXIS,
        default_hbm_resident=False,
    )
    geom_first = replace(
        _base_csa2_geometry(),
        num_layers=_FOUR,
        layer_types=("full_attention",) * _FOUR,
        ffn_kinds=("dense",) * _FOUR,
        n_moe_layers=0,
        n_dense_layers=_FOUR,
        num_experts=0,
        top_k=0,
        sparse_attn=None,
        host_tables=(shared_table,),
    )
    sh_first = rf.StepShape(
        batch=_EIGHT, rows_per_seq=1, context=1024, host_table_residency="first"
    )
    direct_mods = rf.pass_costs(
        geom_first, par_pp2_tp4, sh_first, rf.Dtypes(), chip=chip
    )
    direct_tbl = [m for m in direct_mods if m.name == "host_table_engram"]
    assert len(direct_tbl) == 1
    stage0_mods = rf.pass_costs(
        stage_slice_geometry(geom_first, 0, _PP2),
        rf.Parallel(tp=_TP4, pp=1),
        sh_first,
        rf.Dtypes(),
        chip=chip,
    )
    stage1_mods = rf.pass_costs(
        stage_slice_geometry(geom_first, _PP2, _FOUR),
        rf.Parallel(tp=_TP4, pp=1),
        sh_first,
        rf.Dtypes(),
        chip=chip,
    )
    stage0_tbl = next(m for m in stage0_mods if m.name == "host_table_engram")
    stage1_tbl = next(m for m in stage1_mods if m.name == "host_table_engram")
    assert stage0_tbl.pcie_h2d_s == 0.0
    assert stage1_tbl.pcie_h2d_s > 0.0
    assert stage1_tbl.hbm_bytes == 0.0
    assert direct_tbl[0].pcie_h2d_s == pytest.approx(stage1_tbl.pcie_h2d_s, rel=1e-12)
    assert direct_tbl[0].hbm_bytes == pytest.approx(stage1_tbl.hbm_bytes, rel=1e-12)


def test_host_table_pcie_caps_capacity_ceilings_and_merge_binding() -> None:
    """Verify heavy host-table PCIe dominates bounds, capacities, and sum binding."""
    table = HostTableSpec(
        name="engram",
        layer_ids=(0, 1),
        elem_count=100_000,
        h2d_bytes_per_tok=16_000_000.0,
        state_bytes_per_req=0.0,
        dense_proj_params=0,
        shard_axis=_UNSHARDED_AXIS,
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
    par1 = rf.Parallel(tp=_TP4, pp=1, ranks_per_chip=chip.cores_per_chip)
    shape = rf.StepShape(batch=_FOUR, context=128, host_table_residency="host")
    sf = step.step_floor(
        geom, chip, par1, shape, step.FloorOptions(dtypes=dtypes, topology=topo)
    )
    assert sf.pcie_s > sf.hbm_bound_s
    assert sf.resource_bound_s == pytest.approx(sf.pcie_s)

    legacy_buckets = step.unpadded_strict_resource_buckets(
        geom, chip, par1, shape, step.UnpaddedFloorOptions(dtypes=dtypes, topology=topo)
    )
    assert len(legacy_buckets) == _LEGACY_BUCKET_COUNT

    scen = rf.TrafficScenario(
        name="pcie-cap",
        isl=64,
        osl=65,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_EIGHT,),
        kv_working_set_turns=1.0,
        host_table_residency="host",
    )
    solve_ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    par_pp2 = rf.Parallel(tp=2, pp=_PP2, ranks_per_chip=chip.cores_per_chip)
    bound_pp2 = _context_to_bound_input(solve_ctx, topo, par_pp2)
    pp_sf = _eval_pp_bound_decode_cycle(bound_pp2, 3)
    expected_pp_pcie = (3.0 / _TWO) * (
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
    assert _mixed_capacity_work_bound(bound_pp1, _FOUR, instances=1) == pytest.approx(
        1.0 / pcie_req_s, rel=_REL_TOL
    )
    assert _disagg_capacity_work_bound(
        bound_pp1, par1, topo, (1, 1, _FOUR)
    ) == pytest.approx(1.0 / disagg_pcie_s, rel=_REL_TOL)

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
        b_hbm_max=_EIGHT,
        kv_bytes_per_tok=1.0,
        physical_batch_cap=_EIGHT,
        offload_b_per_core=0.0,
    )
    assert _prefill_unit_capacity_rate(solve_ctx, pref_opt) == pytest.approx(
        1.0 / (float(scen.isl) * pcie_per_tok_req), rel=_REL_TOL
    )
    assert _decode_unit_capacity_rate(solve_ctx, dec_state, _FOUR) == pytest.approx(
        1.0 / (float(scen.osl - 1) * pcie_per_tok_req), rel=_REL_TOL
    )

    # _merge_stage_floors(reduce="sum") reports "pcie" when PCIe dominates.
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
    merged = _merge_stage_floors([s0, s1], reduce="sum")
    assert merged.pcie_s == pytest.approx(0.05)
    assert merged.binding == "pcie"


def test_ple_layer_ids_sorting_and_host_table_ple_dedup() -> None:
    """Verify 1-based ple_layer_ids, unsorted sorting, and PLE HBM/elem physics."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    text_cfg = dict(base_cfg["text_config"])
    text_cfg["ple_layer_ids"] = [_PP2]
    assert rf.from_hf_config({**base_cfg, "text_config": text_cfg}).ple_layer_ids == (
        1,
    )
    for bad_ids in ([0], [61]):
        bad_text = dict(base_cfg["text_config"])
        bad_text["ple_layer_ids"] = bad_ids
        with pytest.raises(ValueError, match="ple_layer_ids"):
            rf.from_hf_config({**base_cfg, "text_config": bad_text})

    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=_EIGHT, ep=_EIGHT, moe="ep")
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    identity = ModelIdentity("synthetic", "synthetic", ())

    glm_base = load_locked_config("glm_5_2_fp8.json")
    engram_common = {
        **glm_base,
        "engram_head_dim": 128,
        "engram_n_heads": 4,
        "engram_max_ngram_size": 3,
    }
    g_eng_s = _extract_geometry_for_identity(
        {
            **engram_common,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [1000, 2000],
        },
        identity,
    )
    g_eng_u = _extract_geometry_for_identity(
        {
            **engram_common,
            "engram_layer_ids": [14, 1],
            "engram_num_embeddings": [2000, 1000],
        },
        identity,
    )
    assert _compute_w_host_tables(
        slice_geometry_layers(g_eng_u, 0, 10), dt, par, "first", chip
    ) == pytest.approx(
        _compute_w_host_tables(
            slice_geometry_layers(g_eng_s, 0, 10), dt, par, "first", chip
        ),
        rel=_REL_TOL,
    )

    qwen_tc = dict(base_cfg["text_config"])
    qwen_tc["per_layer_input_dim"] = 256
    qwen_tc["ngram_size"] = 3
    qwen_tc["heads_per_ngram"] = 4
    qwen_tc["ngram_vocab_size_base"] = 10000
    g_ple_s = _extract_geometry_for_identity(
        {**base_cfg, "text_config": {**qwen_tc, "ple_layer_ids": [1, 30]}},
        identity,
    )
    g_ple_u = _extract_geometry_for_identity(
        {**base_cfg, "text_config": {**qwen_tc, "ple_layer_ids": [30, 1]}},
        identity,
    )
    assert _compute_w_host_tables(
        slice_geometry_layers(g_ple_u, 0, 16), dt, par, "first", chip
    ) == pytest.approx(
        _compute_w_host_tables(
            slice_geometry_layers(g_ple_s, 0, 16), dt, par, "first", chip
        ),
        rel=_REL_TOL,
    )

    # PLE host table overrides plain _compute_ple_cost module and checks unit H2D.
    ple_tables = resolve_ple_host_tables(
        ({"ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 127},),
        (0, 1),
        (256, 1, 128),
    )
    assert modules.host_table_elem_bytes(ple_tables[0], dt) == pytest.approx(FP8_BYTES)
    assert host_table_h2d_bytes_per_tok(ple_tables[0], dt) == pytest.approx(256.0)
    ple_geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        ple_dim=256,
        host_tables=ple_tables,
    )
    ple_mods = modules.pass_costs(
        ple_geom,
        rf.Parallel(tp=_EIGHT),
        rf.StepShape(batch=4, rows_per_seq=1, context=128, host_table_residency="host"),
        dt,
        chip=chip,
    )
    mod_names = {m.name for m in ple_mods}
    assert "ple" not in mod_names
    assert "host_table_ple" in mod_names


def test_pp_host_tables_stage0_pcie_and_pinned_pp_part_parity() -> None:
    """Verify PP stage0 host-table PCIe parity and pinned pp_part HBM/TTFT parity."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES
    )
    tbl_s0 = HostTableSpec(
        name="engram_s0",
        layer_ids=(0,),
        elem_count=100_000,
        h2d_bytes_per_tok=16_000_000.0,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom_pp2 = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        host_tables=(tbl_s0,),
    )
    par_pp2 = rf.Parallel(tp=2, pp=_PP2, ranks_per_chip=chip.cores_per_chip)
    sh_dec = rf.StepShape(
        batch=_FOUR, rows_per_seq=1, context=128, host_table_residency="host"
    )
    mods_pp2 = modules.pass_costs(geom_pp2, par_pp2, sh_dec, dt, chip=chip)
    stage0_mods = modules.pass_costs(
        slice_geometry_layers(geom_pp2, 0, _PP2),
        replace(par_pp2, pp=1),
        sh_dec,
        dt,
        chip=chip,
        include_embed=True,
        include_lm_head=False,
    )
    assert sum(m.pcie_h2d_s for m in mods_pp2) == pytest.approx(
        sum(m.pcie_h2d_s for m in stage0_mods)
    )

    geom_40 = _csa2_40_host_table_geometry()
    par_40 = rf.Parallel(tp=2, pp=_FOUR, ranks_per_chip=2, mesh_axes=(2, 2, 1, 1))
    pinned_part = (10, 10, 10, 10)

    def _ctx(scenario: rf.TrafficScenario) -> _SolveContext:
        """Build disagg solve context for pinned vs default PP comparison."""
        return replace(
            _solve_ctx_for_test(geom_40, dt, chip, scenario),
            mode="disagg",
            max_chips=_FOUR,
        )

    host_sc = replace(
        make_scenario("host", isl=8192, osl=256), host_table_residency="host"
    )
    host_pref = _build_prefill_option(_ctx(host_sc), topo, par_40, pp_part=pinned_part)
    assert host_pref is not None

    for off_gb, residency in ((0.0, "first"), (64.0, "hbm"), (0.0, "host")):
        sc = replace(
            make_scenario("case", isl=8192, osl=256, kv_offload_gb=off_gb),
            host_table_residency=residency,
        )
        ctx = _ctx(sc)
        pref_def = _build_prefill_option(ctx, topo, par_40)
        pref_pin = _build_prefill_option(ctx, topo, par_40, pp_part=pinned_part)
        assert pref_def is not None
        assert pref_pin is not None
        assert pref_pin.hbm_bd.total == pref_def.hbm_bd.total
        assert pref_pin.ttft_ms == pref_def.ttft_ms
        dec_def = _decode_capacity_profile(ctx, par_40)
        dec_pin = _decode_capacity_profile(ctx, par_40, pp_part=pinned_part)
        for fld in fields(dec_def):
            assert getattr(dec_pin, fld.name) == getattr(dec_def, fld.name)
        if residency in ("first", "hbm"):
            assert pref_pin.hbm_bd.total > host_pref.hbm_bd.total
            assert dec_pin.hbm_c1 > host_pref.hbm_bd.total


def test_host_table_validation_guards_hf_loader_and_allowlists() -> None:
    """Verify host-table validation guards, modules_to_convert, and allowlists."""
    # modules_to_convert permits host-table targets, rejects attention/mlp targets.
    ok_cfg: dict[str, object] = {
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            "modules_to_not_convert": ["lm_head"],
        },
    }
    ok_dt = rf.dtypes_from_hf_config(ok_cfg)
    assert ok_dt.w_expert == pytest.approx(FP8_BYTES + FP32_BYTES / (128.0 * 128.0))
    bad_qcfg: dict[str, object] = {
        "quant_method": "fp8",
        "modules_to_convert": ["model.layers.0.self_attn.q_proj"],
    }
    glm_base = load_locked_config("glm_5_2_fp8.json")
    raw_sub = glm_base.get("text_config")
    base_qcfg = (
        raw_sub["quantization_config"]
        if isinstance(raw_sub, dict)
        else glm_base["quantization_config"]
    )
    assert isinstance(base_qcfg, dict)
    ok_audit_qcfg: dict[str, object] = {
        **base_qcfg,
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    }
    ok_audit_cfg: dict[str, object] = (
        {**glm_base, "text_config": {**raw_sub, "quantization_config": ok_audit_qcfg}}
        if isinstance(raw_sub, dict)
        else {**glm_base, "quantization_config": ok_audit_qcfg}
    )
    audit_ok = rf.audit_hf_config(ok_audit_cfg)
    assert audit_ok.onboarding_tier == "tier0_ready"
    assert audit_ok.unmapped_structural_keys == ()
    bad_cfg: dict[str, object] = (
        {**glm_base, "text_config": {**raw_sub, "quantization_config": bad_qcfg}}
        if isinstance(raw_sub, dict)
        else {**glm_base, "quantization_config": bad_qcfg}
    )
    audit_bad = rf.audit_hf_config(bad_cfg)
    assert audit_bad.onboarding_tier == "tier1_config_needed"
    assert any("modules_to_convert" in reason for reason in audit_bad.blocking_reasons)
    with pytest.raises(ValueError, match="modules_to_convert"):
        validate_quant_config_mapping(bad_qcfg)

    bad_residency = cast("HostTableResidency", "all")
    with pytest.raises(ValueError, match="host_table_residency"):
        rf.SeqKvLayout(seqs_per_dp=1, context=1024, host_table_residency=bad_residency)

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

    glm_base = load_locked_config("glm_5_2_fp8.json")
    qwen_base = load_locked_config("qwen3_5_397b_fp8.json")
    for cfg_base, extra in (
        (glm_base, {"engram_layer_ids": [1], "engram_num_embeddings": [1024]}),
        (
            qwen_base,
            {"ngram_size": 3, "heads_per_ngram": 4, "ngram_vocab_size_base": 1000},
        ),
    ):
        mut = dict(cfg_base)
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


def test_host_table_residency_solver_and_kv_fit() -> None:
    """Verify solver PP/crossover propagation and KvFit residency."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES
    )
    heavy_h2d_per_tok = 16_000_000.0
    tbl_h4 = HostTableSpec(
        name="engram_h4",
        layer_ids=(0, 1, 2, 3),
        elem_count=_HOST_TABLE_L0_ELEMS,
        h2d_bytes_per_tok=heavy_h2d_per_tok,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom_h4 = replace(_base_csa2_geometry(), host_tables=(tbl_h4,))
    for pp_deg, residency in itertools.product((1, _PP2), _RESIDENCIES_BINARY):
        scen = rf.TrafficScenario(
            name=f"res-pp{pp_deg}-{residency}",
            isl=4096,
            osl=128,
            prefix_hit_rate=0.0,
            accept_len=2.0,
            think_time_s=0.0,
            concurrencies=(_FOUR,),
            kv_working_set_turns=1.0,
            host_table_residency=residency,
        )
        ctx = _solve_ctx_for_test(geom_h4, dt, chip, scen)
        par = rf.Parallel(tp=2, pp=pp_deg, ranks_per_chip=chip.cores_per_chip)
        bound_in = _context_to_bound_input(ctx, topo, par)
        dec_serial, dec_hard, _binding, dec_times = _eval_pp_decode_floor_times(
            ctx, _PpDecodeQuery(topo, par, _FOUR)
        )
        dec_cycle = _eval_pp_bound_decode_cycle(bound_in, _FOUR)
        assert dec_serial > 0.0
        assert dec_hard > 0.0
        if residency == "host":
            assert dec_cycle.pcie_s > 0.0
            assert dec_times.binding == "pcie"
        else:
            assert dec_cycle.pcie_s == 0.0
            assert dec_times.binding != "pcie"
        if pp_deg >= _PP2:
            lb_s, _ = _pp_chunk_interval_lower_bound(ctx, (topo, par), 0.25, (1, 2))
            assert lb_s > 0.0
        assert _mixed_capacity_unit_rate(bound_in, _FOUR) > 0.0

    # KvFitInput propagates host_table_residency cleanly.
    tbl_kv = HostTableSpec(
        name="engram_kv",
        layer_ids=(0,),
        elem_count=10_000_000,
        h2d_bytes_per_tok=16_000.0,
        shard_axis="tp",
        default_hbm_resident=False,
    )
    geom_kv = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        host_tables=(tbl_kv,),
    )
    par_kv = rf.Parallel(tp=_EIGHT)
    b_kv, fix_kv = memory.kv_bytes_per_core_parts(
        geom_kv, dt, par_kv, 1024, physical=True, chip=chip
    )
    w_host = rf.hbm_footprint_per_core_bytes(
        geom_kv,
        dt,
        par_kv,
        rf.SeqKvLayout(0, 0, host_table_residency="host"),
        chip=chip,
    )
    w_hbm = rf.hbm_footprint_per_core_bytes(
        geom_kv, dt, par_kv, rf.SeqKvLayout(0, 0, host_table_residency="hbm"), chip=chip
    )
    kv_fit_host = rf.KvFitInput(
        working_set_batch=1,
        ctx_full=1024,
        hbm_limit_b=chip.hbm_bytes,
        w_base_b=w_host,
        b_kv_phys_core=b_kv,
        offload_b_per_core=0.0,
        prefix_hit_rate=_HALF,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=fix_kv,
        host_table_residency="host",
    )
    kv_fit_hbm = replace(kv_fit_host, w_base_b=w_hbm, host_table_residency="hbm")
    assert kv_fit_host.host_table_residency == "host"
    assert kv_fit_hbm.host_table_residency == "hbm"
    cap_host, _ = memory.kv_capacity_and_hit_rate(
        geom_kv, dt, par_kv, 1, kv_fit_host, chip=chip
    )
    cap_hbm, _ = memory.kv_capacity_and_hit_rate(
        geom_kv, dt, par_kv, 1, kv_fit_hbm, chip=chip
    )
    assert cap_hbm < cap_host


def test_host_table_cli_fail_closed_and_emit_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI fail-closed checks, plan/explain, and emit provenance."""
    chip = rf.CHIPS["tpu7x"]
    heavy_h2d_per_tok = 16_000_000.0
    tbl_h4 = HostTableSpec(
        name="engram_h4",
        layer_ids=(0, 1, 2, 3),
        elem_count=_HOST_TABLE_L0_ELEMS,
        h2d_bytes_per_tok=heavy_h2d_per_tok,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom_h4 = replace(_base_csa2_geometry(), host_tables=(tbl_h4,))
    qwen_path = str(_FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    qwen_geom = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    parser = cli.build_parser()
    bad_cli = [
        "solve",
        "--config",
        qwen_path,
        "--example-scenario",
        "chat-8k1k",
        "--max-chips",
        "8",
        "--host-table-residency",
        "first",
    ]
    with pytest.raises(ValueError, match="host_tables"):
        cli.validate_cli_geometry_flags(parser.parse_args(bad_cli), qwen_geom)
    assert cli.main(bad_cli) == cli.EXIT_ERROR
    assert "host_tables" in capsys.readouterr().err
    assert (
        cli.main(
            [
                "solve",
                "--assumptions",
                "--config",
                qwen_path,
                "--host-table-residency",
                "first",
            ]
        )
        == _CLI_USAGE_EXIT
    )
    capsys.readouterr()

    glm_cfg = load_locked_config("glm_5_2_fp8.json")
    engram_cfg = {
        **glm_cfg,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [65536],
        "engram_head_dim": 128,
        "engram_n_heads": 4,
        "engram_max_ngram_size": 3,
    }
    engram_file = tmp_path / "engram_cli.json"
    engram_file.write_text(json.dumps(engram_cfg), encoding="utf-8")
    orig_models = rf.geometry.SUPPORTED_MODELS
    try:
        glm_engram_spec = replace(
            orig_models["glm_moe_dsa"], allowed_primitives=frozenset({"engram"})
        )
        rf.geometry.SUPPORTED_MODELS = {**orig_models, "glm_moe_dsa": glm_engram_spec}
        assert (
            cli.main(
                [
                    "plan",
                    "--config",
                    str(engram_file),
                    "--tp",
                    "8",
                    "--host-table-residency",
                    "host",
                    "--json",
                ]
            )
            == 0
        )
        assert (
            cli.main(
                [
                    "explain",
                    "--config",
                    str(engram_file),
                    "--tp",
                    "8",
                    "--rows-per-seq",
                    "4",
                    "--host-table-residency",
                    "host",
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()
    finally:
        rf.geometry.SUPPORTED_MODELS = orig_models

    scen_prov = replace(
        rf.build_example_scenario("chat-8k1k"),
        concurrencies=(1,),
        host_table_residency="first",
    )
    plan_prov = rf.solve_serving_plan(
        geom_h4,
        rf.Dtypes(),
        chip,
        scen_prov,
        rf.SolveOptions(mode="mixed", max_chips=_FOUR, compute_crossovers=False),
    )
    payload_prov = emit.build_solve_payload(
        plan_prov, chip=chip, dtypes=rf.Dtypes(), model="synthetic_host_table"
    )
    supplied = {
        entry["flag"]: entry for entry in payload_prov["provenance"]["supplied_values"]
    }
    assert supplied["--host-table-residency"]["value"] == "first"


def test_legacy_mtp_strips_target_host_tables_and_sparse_attn() -> None:
    """Verify legacy MTP drops target host_tables and sparse_attn."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    parallel = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    host_tbl = HostTableSpec(
        name="target_tbl",
        layer_ids=(0, 2),
        elem_count=_TP_SHARDED_HOST_ELEMS,
        default_hbm_resident=False,
        shard_axis="tp",
        h2d_bytes_per_tok=_TP_SHARDED_HOST_H2D_BYTES,
        dense_proj_params=_HOST_TABLE_PROJ_ELEMS,
    )
    qsa_sparse = SparseAttnSpec(
        kind="qsa",
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 3),
        compressed_key_bytes_per_tok=_QSA_COMP_K_BYTES,
        fixed_state_page_bytes=_QSA_FIXED_STATE_BYTES,
    )
    qsa_geom = rf.ModelGeometry(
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
        mtp_layers=1,
        mtp_inter=512,
        qsa_budget=2048,
        index_n_heads=4,
        index_head_dim=128,
        sparse_attn=qsa_sparse,
        host_tables=(host_tbl,),
    )
    clean_geom = replace(qsa_geom, host_tables=())
    opts = rf.FloorOptions(dtypes=dtypes)
    target_only = step.step_floor(
        qsa_geom,
        chip,
        parallel,
        rf.StepShape(
            batch=4, rows_per_seq=3, context=2048, host_table_residency="host"
        ),
        opts,
    )
    spec_floor = step.spec_cycle_floor(
        qsa_geom,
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

    draft_gqa = next(mod for mod in spec_floor.modules if mod.name == "draft_gqa")
    expected_draft_gqa = next(
        mod
        for mod in step.step_floor(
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


def test_balanced_pp_stage_floor_dual_hc_prefill_ownership() -> None:
    """Verify dual-HC PP4 prefill unpadded stage respects lm_head ownership."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    fopts = rf.FloorOptions(dtypes=dtypes, topology=topo)
    uopts = step.UnpaddedFloorOptions(dtypes=dtypes, topology=topo)
    prefill_toks = 8192
    qwen_layers = 48
    qwen_pp = 4
    qwen_tp = 2
    qwen_hidden = 2560
    qwen_hc_mult = 4
    qwen_hc_lowrank = 320
    qwen_heads = 24
    qwen_kv_heads = 2
    qwen_head_dim = 256
    qwen_k_heads = 16
    qwen_v_heads = 32
    qwen_k_dim = 128
    qwen_v_dim = 128
    qwen_conv = 4
    qwen_experts = 512
    qwen_topk = 10
    qwen_moe_inter = 640
    qwen_vocab = 248_320
    qwen_pattern = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    qwen_geom = rf.ModelGeometry(
        hidden=qwen_hidden,
        num_layers=qwen_layers,
        layer_types=qwen_pattern * (qwen_layers // len(qwen_pattern)),
        num_heads=qwen_heads,
        num_kv_heads=qwen_kv_heads,
        head_dim=qwen_head_dim,
        attn_output_gate=True,
        linear_k_heads=qwen_k_heads,
        linear_v_heads=qwen_v_heads,
        linear_k_dim=qwen_k_dim,
        linear_v_dim=qwen_v_dim,
        conv_kernel=qwen_conv,
        num_experts=qwen_experts,
        top_k=qwen_topk,
        moe_inter=qwen_moe_inter,
        shared_inter=0,
        vocab=qwen_vocab,
        mtp_layers=0,
        hc_mult=qwen_hc_mult,
        hc_lowrank=qwen_hc_lowrank,
        ple_dim=qwen_hidden,
        ple_layer_ids=(0,),
        host_tables=(
            HostTableSpec(
                name="ple_l0",
                layer_ids=(0,),
                elem_count=qwen_vocab * qwen_hidden,
                default_hbm_resident=False,
                shard_axis="dp_local",
                h2d_bytes_per_tok=float(qwen_hidden) * BF16_BYTES,
                dense_proj_params=0,
            ),
        ),
    )
    qwen_par = rf.Parallel(tp=qwen_tp, pp=qwen_pp, ranks_per_chip=chip.cores_per_chip)
    qwen_shape = rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=prefill_toks)
    qwen_part = tuple(
        end - start
        for start, end in balanced_pp_stage_ranges(qwen_geom.num_layers, qwen_pp)
    )
    uh, um, uv, _, up = step.unpadded_strict_resource_buckets_with_pcie(
        qwen_geom, chip, qwen_par, qwen_shape, uopts
    )
    qwen_sf = scale_pp_stage_floor(
        qwen_geom, chip, qwen_par, (qwen_shape, fopts), qwen_part, reduce="max"
    )
    assert max(uh, um, uv, up) <= qwen_sf.hard_floor_s * (1.0 + _REL_TOL)


def test_balanced_pp_stage_floor_60l_no_host_tables_parity() -> None:
    """Verify 60L PP8 decode parity between step_floor and scale_pp_stage_floor."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    fopts = rf.FloorOptions(dtypes=dtypes, topology=topo)
    uopts = step.UnpaddedFloorOptions(dtypes=dtypes, topology=topo)
    minimax_layers = 60
    minimax_pp = 8
    minimax_hidden = 6144
    minimax_heads = 64
    minimax_kv_heads = 4
    minimax_head_dim = 128
    minimax_experts = 128
    minimax_topk = 4
    minimax_moe_inter = 3072
    minimax_vocab = 200_064
    decode_batch = 16
    decode_ctx = 32_768
    minimax_geom = rf.ModelGeometry(
        hidden=minimax_hidden,
        num_layers=minimax_layers,
        layer_types=("full_attention",) * minimax_layers,
        num_heads=minimax_heads,
        num_kv_heads=minimax_kv_heads,
        head_dim=minimax_head_dim,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=minimax_experts,
        top_k=minimax_topk,
        moe_inter=minimax_moe_inter,
        shared_inter=0,
        vocab=minimax_vocab,
        mtp_layers=0,
        host_tables=(),
    )
    minimax_par = rf.Parallel(tp=1, pp=minimax_pp, ranks_per_chip=chip.cores_per_chip)
    minimax_shape = rf.StepShape(batch=decode_batch, rows_per_seq=1, context=decode_ctx)
    minimax_part = tuple(
        end - start
        for start, end in balanced_pp_stage_ranges(minimax_geom.num_layers, minimax_pp)
    )
    step_fl = step.step_floor(minimax_geom, chip, minimax_par, minimax_shape, fopts)
    minimax_sf = scale_pp_stage_floor(
        minimax_geom,
        chip,
        minimax_par,
        (minimax_shape, fopts),
        minimax_part,
        reduce="max",
    )
    assert step_fl.hard_floor_s == pytest.approx(minimax_sf.hard_floor_s, rel=_REL_TOL)
    assert step_fl.hbm_bound_s == pytest.approx(minimax_sf.hbm_bound_s, rel=_REL_TOL)
    mh, mm, mv, _, mp = step.unpadded_strict_resource_buckets_with_pcie(
        minimax_geom, chip, minimax_par, minimax_shape, uopts
    )
    assert max(mh, mm, mv, mp) <= minimax_sf.hard_floor_s * (1.0 + _REL_TOL)


def test_legacy_mtp_hbm_breakdown_with_host_table_on_later_layer() -> None:
    """Verify MTP HBM sizing clears host_tables and ple_layer_ids in draft copies."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=_TP4, pp=1, ep=_TP4, moe="ep")
    layout = rf.SeqKvLayout(seqs_per_dp=1, context=128)
    tbl_l2 = HostTableSpec(
        name="engram_l2",
        layer_ids=(2,),
        elem_count=_HOST_TABLE_L0_ELEMS,
        default_hbm_resident=False,
        dense_proj_params=0,
    )
    geom_no_mtp = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("full_attention",) * _FOUR,
        num_experts=_EIGHT,
        top_k=2,
        moe_inter=512,
        dense_inter=0,
        ffn_kinds=("moe",) * _FOUR,
        ple_dim=256,
        ple_layer_ids=(2,),
        host_tables=(tbl_l2,),
        mtp_layers=0,
    )
    geom_mtp = replace(geom_no_mtp, mtp_layers=1)
    bd_no_mtp = rf.hbm_breakdown_per_core_bytes(
        geom_no_mtp, dtypes, par, layout, chip=chip
    )
    bd_mtp = rf.hbm_breakdown_per_core_bytes(geom_mtp, dtypes, par, layout, chip=chip)
    assert bd_mtp.weights > bd_no_mtp.weights > 0.0
    geom_no_tbl = replace(geom_mtp, host_tables=(), ple_layer_ids=())
    bd_no_tbl = rf.hbm_breakdown_per_core_bytes(
        geom_no_tbl, dtypes, par, layout, chip=chip
    )
    assert bd_mtp.weights == pytest.approx(bd_no_tbl.weights)


def test_solve_assumptions_does_not_load_model_without_geometry_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --assumptions skips loading unless a geometry flag is set."""
    cfg_path = tmp_path / "unlisted.json"
    cfg_path.write_text(
        json.dumps({"model_type": "unlisted_demo_arch", "hidden_size": 1024}),
        encoding="utf-8",
    )
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps({"num_hidden_layers": 1}), encoding="utf-8")
    load_calls = 0
    orig_load = cli._load_cli_geometry

    def _counting_load(
        source: str,
        *,
        hf_overrides: dict[str, object] | None = None,
        draft_config_path: str | None = None,
    ) -> tuple[
        dict[str, object], rf.ModelGeometry, str | None, dict[str, object] | None
    ]:
        """Count invocations before delegating to _load_cli_geometry."""
        nonlocal load_calls
        load_calls += 1
        return orig_load(
            source,
            hf_overrides=hf_overrides,
            draft_config_path=draft_config_path,
        )

    monkeypatch.setattr(cli, "_load_cli_geometry", _counting_load)
    for extra in (
        [],
        ["--host-table-residency", "auto"],
        ["--execution", "full"],
    ):
        rc = cli.main(["solve", "--assumptions", "--config", str(cfg_path), *extra])
        assert rc == 0
        assert capsys.readouterr().out
    assert load_calls == 0

    for expected_calls, extra in enumerate(
        (
            ["--host-table-residency", "hbm"],
            ["--draft-config", str(draft_path)],
            ["--draft-kv-dtype", "fp8"],
            ["--execution", "ced"],
            ["--prefill-draft"],
        ),
        start=1,
    ):
        rc_geom = cli.main(
            ["solve", "--assumptions", "--config", str(cfg_path), *extra]
        )
        assert rc_geom == cli.EXIT_ERROR
        assert load_calls == expected_calls
        assert "ERROR:" in capsys.readouterr().err

    def _failing_load(
        source: str,
        *,
        hf_overrides: dict[str, object] | None = None,
        draft_config_path: str | None = None,
    ) -> tuple[
        dict[str, object], rf.ModelGeometry, str | None, dict[str, object] | None
    ]:
        """Simulate a failed remote HuggingFace config fetch."""
        assert source == "org/repo"
        assert hf_overrides is None
        assert draft_config_path is None
        msg = "offline fetch failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(cli, "_load_cli_geometry", _failing_load)
    rc_err = cli.main(
        [
            "solve",
            "--assumptions",
            "--model",
            "org/repo",
            "--host-table-residency",
            "host",
        ]
    )
    err_text = capsys.readouterr().err
    assert rc_err == cli.EXIT_ERROR
    assert "ERROR:" in err_text
    assert "offline fetch failed" in err_text


def test_host_table_residency_modes_single_source() -> None:
    """Verify HOST_TABLE_RESIDENCY_MODES is derived once and shared everywhere."""
    modes = geometry.HOST_TABLE_RESIDENCY_MODES
    assert modes == get_args(HostTableResidency.__value__)
    assert modes == ("auto", "hbm", "host", "first")
    assert memory.HOST_TABLE_RESIDENCY_MODES is modes
    assert schema.HOST_TABLE_RESIDENCY_MODES is modes
    assert cli.HOST_TABLE_RESIDENCY_MODES is modes
    parser = cli.build_parser()
    sub_parsers = [
        sub
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for sub in action.choices.values()
    ]
    residency_actions = [
        action
        for sub in (parser, *sub_parsers)
        for action in sub._actions
        if "--host-table-residency" in action.option_strings
    ]
    assert residency_actions
    for action in residency_actions:
        assert action.choices is not None
        assert tuple(action.choices) == modes
    bad = cast("HostTableResidency", "invalid_mode")
    with pytest.raises(ValueError, match="host_table_residency"):
        rf.SeqKvLayout(seqs_per_dp=1, context=128, host_table_residency=bad)
    with pytest.raises(ValueError, match="host_table_residency"):
        replace(make_scenario("bad-res"), host_table_residency=bad)


@pytest.mark.parametrize("fixture_name", _MANIFEST_FIXTURES)
def test_spec_cycle_floor_matches_step_floor_at_pp(fixture_name: str) -> None:
    """Verify spec_cycle_floor matches step_floor (k=0) and partition floor (k=2)."""
    chip = rf.CHIPS["tpu7x"]
    bundle = load_locked_bundle(fixture_name)
    batch = 4
    ctx = 1024
    spec_k = 2
    for pp in (_PP2, _PP4, _PP8):
        topo = rf.TOPOLOGIES[_PP_TOPOLOGY_BY_DEGREE[pp]]
        par = rf.Parallel(tp=_TP8, pp=pp, ranks_per_chip=chip.cores_per_chip)
        opts = rf.FloorOptions(dtypes=bundle.dtypes, topology=topo)
        shape = rf.StepShape(batch=batch, context=ctx)
        st_fl = step.step_floor(bundle.geometry, chip, par, shape, opts)
        sp0 = step.spec_cycle_floor(
            bundle.geometry,
            chip,
            par,
            rf.SpecShape(batch=batch, context=ctx, spec_k=0),
            opts,
        )
        assert sp0 == st_fl
        pp_part = tuple(
            end - start
            for start, end in balanced_pp_stage_ranges(bundle.geometry.num_layers, pp)
        )
        sp2 = step.spec_cycle_floor(
            bundle.geometry,
            chip,
            par,
            rf.SpecShape(batch=batch, context=ctx, spec_k=spec_k),
            opts,
        )
        part2 = scale_pp_stage_floor(
            bundle.geometry,
            chip,
            par,
            (shape, opts),
            pp_part,
            reduce="max",
            spec_k=spec_k,
        )
        assert sp2.hard_floor_s == part2.hard_floor_s
        assert sp2.serial_estimate_s == part2.serial_estimate_s


@pytest.mark.parametrize("w_aux_dtype", ["fp8", "int8"])
def test_legacy_ple_cost_unchanged_from_base_dtype_routing(w_aux_dtype: str) -> None:
    """Verify legacy PLE routes FLOPs by byte width, ignoring w_aux_dtype."""
    base_chip = rf.CHIPS["tpu7x"]
    int8_chip = replace(base_chip, int8_flops=base_chip.fp8_flops)
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        ple_dim=256,
        ple_layer_ids=(0, 1),
        host_tables=(),
    )
    par = rf.Parallel(tp=1, pp=1)
    shape = rf.StepShape(batch=4, context=128)
    base_dt = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, w_aux_dtype="", act="a8")
    test_dt = replace(base_dt, w_aux_dtype=w_aux_dtype)
    for chip in (base_chip, int8_chip):
        base_ple = next(
            m
            for m in modules.pass_costs(geom, par, shape, base_dt, chip=chip)
            if m.name == "ple"
        )
        got_ple = next(
            m
            for m in modules.pass_costs(geom, par, shape, test_dt, chip=chip)
            if m.name == "ple"
        )
        assert got_ple.fp8_flops == base_ple.fp8_flops
        assert got_ple.fp8_flops > 0.0
        assert got_ple.int8_flops == 0.0
        assert got_ple.bf16_flops == 0.0


def test_zero_weight_vector_bound_uses_slowest_stage() -> None:
    """Verify PP8 zero-weight vector bound matches PP1 bound of the slowest stage."""
    chip = rf.CHIPS["tpu7x"]
    n_layers = 60
    slow_stage_layers = 7
    expected_tuple_len = 4
    geom = rf.ModelGeometry(
        hidden=6144,
        num_layers=n_layers,
        layer_types=("full_attention",) * n_layers,
        num_heads=64,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=128,
        top_k=4,
        moe_inter=3072,
        shared_inter=0,
        vocab=200_064,
        mtp_layers=0,
        host_tables=(
            HostTableSpec(
                name="heavy_last",
                layer_ids=(n_layers - 1,),
                elem_count=1000,
                h2d_bytes_per_tok=1.0e9,
                default_hbm_resident=False,
            ),
        ),
    )
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_expert_dtype="mxfp4", kv=FP8_BYTES
    )
    par_pp8 = rf.Parallel(tp=1, pp=_PP8, ranks_per_chip=chip.cores_per_chip)
    uopts = step.UnpaddedFloorOptions(
        dtypes=dt, topology=rf.TOPOLOGIES["2x2x2"], zero_weights=True
    )
    shape = rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=4096)
    last_stage_geom = slice_geometry_layers(
        geom, n_layers - slow_stage_layers, n_layers
    )
    pp8_buckets = step.unpadded_strict_resource_buckets_with_pcie(
        geom, chip, par_pp8, shape, uopts
    )
    pp1_buckets = step.unpadded_strict_resource_buckets_with_pcie(
        last_stage_geom,
        chip,
        replace(par_pp8, pp=1),
        shape,
        replace(uopts, include_embed=False, include_lm_head=True),
    )
    assert pp8_buckets[2] > 0.0
    assert pp8_buckets[2] == pytest.approx(pp1_buckets[2], rel=1e-12)
    eval_res = step._eval_unpadded_modules(geom, chip, par_pp8, shape, uopts)
    assert len(eval_res) == expected_tuple_len
    assert eval_res[2].num_layers == slow_stage_layers
    assert eval_res[3].pp == 1


def test_hbm_linear_terms_rejects_pp_above_one() -> None:
    """Verify _hbm_linear_terms rejects PP > 1 and matches HBM breakdown at PP = 1."""
    chip = rf.CHIPS["tpu7x"]
    geom = replace(_base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * _FOUR)
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    layout = rf.SeqKvLayout(seqs_per_dp=1, context=128)
    with pytest.raises(ValueError, match="pp"):
        solver._hbm_linear_terms(geom, dt, rf.Parallel(tp=1, pp=_PP2), layout, chip)
    par1 = rf.Parallel(tp=1, pp=1)
    bd0 = rf.hbm_breakdown_per_core_bytes(
        geom, dt, par1, rf.SeqKvLayout(seqs_per_dp=0, context=0), chip=chip
    )
    bd1 = rf.hbm_breakdown_per_core_bytes(geom, dt, par1, layout, chip=chip)
    assert solver._hbm_linear_terms(geom, dt, par1, layout, chip) == (
        bd0.weights,
        bd1.kv,
        bd1.state,
    )


def test_crossover_prune_honors_host_table_residency() -> None:
    """Verify PP2 crossover candidate pruning honors host_table_residency."""
    chip = rf.CHIPS["tpu7x"]
    big_tbl = HostTableSpec(
        name="engram_big",
        layer_ids=(0,),
        elem_count=100_000_000_000,
        fixed_elem_bytes=1.0,
        default_hbm_resident=False,
        shard_axis="dp_local",
        h2d_bytes_per_tok=1024.0,
    )
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        host_tables=(big_tbl,),
    )
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    scen_host = replace(
        make_scenario(
            "t10-host",
            isl=4096,
            osl=512,
            prefix_hit_rate=0.5,
            concurrencies=(8,),
        ),
        host_table_residency="host",
    )
    plan = rf.solve_serving_plan(
        geom,
        dt,
        chip,
        scen_host,
        rf.SolveOptions(
            mode="mixed",
            max_chips=_FOUR,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
            compute_crossovers=False,
        ),
    )
    base_pt = next(pt for pt in plan.candidates if pt.decode_pool.pp == _PP2)
    ctx_tot = scen_host.isl + scen_host.osl
    lk_host = _KvPartsLookup(
        geom, dt, chip, _KvLookupOptions(host_table_residency="host")
    )
    lk_hbm = _KvPartsLookup(
        geom, dt, chip, _KvLookupOptions(host_table_residency="hbm")
    )
    st_host = lk_host.stage_static_bytes(base_pt.decode_pool, ctx_tot)
    st_hbm = lk_hbm.stage_static_bytes(base_pt.decode_pool, ctx_tot)
    assert st_host is not None
    assert st_hbm is not None
    assert st_hbm[0] > st_host[0]
    w_host_gb = st_host[0] / UNIT_GIGA
    w_hbm_gb = st_hbm[0] / UNIT_GIGA
    headroom_roomy_gb = 50.0
    headroom_tight_gb = 2.0
    pt_roomy = replace(
        base_pt,
        decode_pool=replace(
            base_pt.decode_pool,
            hbm_limit_gb=w_hbm_gb + headroom_roomy_gb,
            hbm_weights_gb=1.0,
        ),
        output_throughput_per_chip=100.0,
    )
    pt_tight = replace(
        base_pt,
        decode_pool=replace(
            base_pt.decode_pool,
            hbm_limit_gb=w_host_gb + headroom_tight_gb,
            hbm_weights_gb=1.0,
        ),
        output_throughput_per_chip=50.0,
    )
    scen_hbm = replace(scen_host, host_table_residency="hbm")
    assert rf.prune_sweep_candidates(
        geom, dt, chip, scen_host, (pt_roomy, pt_tight)
    ) == (pt_roomy,)
    assert rf.prune_sweep_candidates(
        geom, dt, chip, scen_hbm, (pt_roomy, pt_tight)
    ) == (pt_roomy, pt_tight)

    spec_geom = replace(geom, mtp_layers=1)
    sweep_results: dict[str, tuple[tuple[float, float] | None, float | None]] = {}
    for residency in ("host", "hbm"):
        spec_scen = replace(
            scen_host,
            host_table_residency=residency,
            spec_tokens=1,
            accept_len=1.5,
        )
        spec_plan = rf.solve_serving_plan(
            spec_geom,
            dt,
            chip,
            spec_scen,
            rf.SolveOptions(
                mode="mixed",
                max_chips=_FOUR,
                topologies=(rf.TOPOLOGIES["2x2x1"],),
                compute_crossovers=False,
            ),
        )
        assert spec_plan.recommended is not None
        sweep_results[residency] = rf.sweep_prefix_hit_crossovers(
            spec_geom, dt, chip, spec_plan
        )
    assert sweep_results["host"][0] is not None
    assert sweep_results["hbm"][0] is not None
    host_rec = rf.solve_serving_plan(
        spec_geom,
        dt,
        chip,
        replace(scen_host, host_table_residency="host", spec_tokens=1, accept_len=1.5),
        rf.SolveOptions(
            mode="mixed",
            max_chips=_FOUR,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
            compute_crossovers=True,
        ),
    )
    assert host_rec.recommended is not None


def test_ple_and_engram_table_resolvers_round_and_reject() -> None:
    """Verify PLE row rounding, conv kernel, split parts, and resolver rejections."""
    dims = (256, 2, 128)
    layers = (0, 2)
    base_cfg: dict[str, object] = {
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 127,
    }
    base_tbl = resolve_ple_host_tables((base_cfg,), layers, dims)[0]
    row_div = 64
    rounded = resolve_ple_host_tables(
        ({**base_cfg, "make_ngram_vocab_size_divisible_by": row_div},), layers, dims
    )[0]
    primes = _ngram_head_vocab_sizes(127, 4, len(layers))
    expected_rows = sum(
        math.ceil(sum(primes[i * 4 : (i + 1) * 4]) / row_div) * row_div
        for i in range(len(layers))
    )
    assert rounded.elem_count == expected_rows * (128 // 4)
    assert rounded.elem_count > base_tbl.elem_count

    conv_k = 4
    conv_tbl = resolve_ple_host_tables(
        ({**base_cfg, "ple_conv_kernel_size": conv_k},), layers, dims
    )[0]
    hc_hidden = dims[0] * dims[1]
    assert conv_tbl.dense_proj_params == (
        base_tbl.dense_proj_params + len(layers) * hc_hidden * conv_k
    )
    expected_state = float(len(layers) * (conv_k - 1) * 3 * hc_hidden) * BF16_BYTES
    assert conv_tbl.state_bytes_per_req == pytest.approx(expected_state)
    conv_k1 = resolve_ple_host_tables(
        ({**base_cfg, "ple_conv_kernel_size": 1},), layers, dims
    )[0]
    assert conv_k1.state_bytes_per_req == 0.0
    assert (
        resolve_ple_host_tables(({**base_cfg, "split_ngram_parts": 2},), layers, dims)[
            0
        ]
        == base_tbl
    )

    for bad_ple, bad_dims, pattern in (
        ({**base_cfg, "split_ngram_parts": 0}, dims, "split_ngram_parts"),
        (
            {**base_cfg, "make_ngram_vocab_size_divisible_by": 0},
            dims,
            "make_ngram_vocab_size_divisible_by",
        ),
        ({**base_cfg, "ple_conv_kernel_size": -1}, dims, "ple_conv_kernel_size"),
        (base_cfg, (256, 2, 130), "divisible by"),
        ({**base_cfg, "ngram_size": 1}, dims, "ngram_size"),
    ):
        with pytest.raises(ValueError, match=pattern):
            resolve_ple_host_tables((bad_ple,), layers, bad_dims)

    ok_engram: dict[str, object] = {
        "engram_layer_ids": [1],
        "engram_num_embeddings": [500],
        "engram_head_dim": 16,
        "engram_n_heads": 2,
        "engram_max_ngram_size": 3,
    }
    engram_tbl = _resolve_engram_host_tables(ok_engram, _FOUR, 256, 2)[0]
    assert engram_tbl.elem_count == 500 * 16
    assert engram_tbl.dense_proj_params == (2 + 1) * 256 * (2 * 2 * 16)
    for bad_engram, pattern in (
        ({**ok_engram, "engram_num_embeddings": [500, 600]}, "length must match"),
        ({**ok_engram, "engram_layer_ids": [_FOUR]}, "out of 0-based range"),
        (
            {
                **ok_engram,
                "engram_layer_ids": [1, 1],
                "engram_num_embeddings": [500, 500],
            },
            "Duplicate",
        ),
        ({**ok_engram, "engram_max_ngram_size": 1}, "engram_max_ngram_size"),
        ({**ok_engram, "engram_head_dim": 0}, "engram_head_dim"),
        ({**ok_engram, "engram_n_heads": 0}, "engram_n_heads"),
        ({**ok_engram, "engram_num_embeddings": [0]}, "engram_num_embeddings"),
    ):
        with pytest.raises(ValueError, match=pattern):
            _resolve_engram_host_tables(bad_engram, _FOUR, 256, 2)


def test_serving_plan_honors_host_table_residency() -> None:
    """Verify serving.plan propagates host_table_residency for spec_window 0 and 1."""
    chip = rf.CHIPS["tpu7x"]
    heavy_tbl = HostTableSpec(
        name="engram_heavy",
        layer_ids=(0, 1, 2, 3),
        elem_count=_HOST_TABLE_L0_ELEMS,
        h2d_bytes_per_tok=16_000_000.0,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * _FOUR,
        mtp_layers=1,
        host_tables=(heavy_tbl,),
    )
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=1, pp=1)
    for spec_window in (0, 1):
        accept_len = 1.5 if spec_window > 0 else None
        row_host = serving.plan(
            geom,
            chip,
            par,
            dt,
            rf.ServingRequest(
                context=128,
                concurrencies=(1,),
                spec_window=spec_window,
                acceptance_length=accept_len,
                host_table_residency="host",
            ),
        )[0]
        row_hbm = serving.plan(
            geom,
            chip,
            par,
            dt,
            rf.ServingRequest(
                context=128,
                concurrencies=(1,),
                spec_window=spec_window,
                acceptance_length=accept_len,
                host_table_residency="hbm",
            ),
        )[0]
        assert row_host.binding == "pcie"
        assert row_hbm.binding != "pcie"
        assert row_host.tpot_floor_ms > row_hbm.tpot_floor_ms


@pytest.mark.parametrize("fixture_name", _MANIFEST_FIXTURES)
def test_balanced_partition_floor_matches_step_floor(fixture_name: str) -> None:
    """Verify scale_pp_stage_floor matches step_floor and shares max-merge tie-break."""
    chip = rf.CHIPS["tpu7x"]
    bundle = load_locked_bundle(fixture_name)
    shape = rf.StepShape(batch=4, context=1024)
    for pp in (_PP2, _PP4, _PP8):
        par = rf.Parallel(tp=_TP8, pp=pp, ranks_per_chip=chip.cores_per_chip)
        opts = rf.FloorOptions(
            dtypes=bundle.dtypes, topology=rf.TOPOLOGIES[_PP_TOPOLOGY_BY_DEGREE[pp]]
        )
        pp_part = tuple(
            end - start
            for start, end in balanced_pp_stage_ranges(bundle.geometry.num_layers, pp)
        )
        st_fl = step.step_floor(bundle.geometry, chip, par, shape, opts)
        part_fl = scale_pp_stage_floor(
            bundle.geometry, chip, par, (shape, opts), pp_part, reduce="max"
        )
        assert st_fl.hard_floor_s == part_fl.hard_floor_s
        assert st_fl.serial_estimate_s == part_fl.serial_estimate_s

    base_fl = rf.StepFloor(
        modules=(),
        hbm_s=1.0,
        matmul_s=0.5,
        vector_s=0.1,
        ici_s=0.2,
        chain_s=0.1,
        hard_floor_s=1.0,
        serial_estimate_s=1.8,
        binding="hbm",
        hbm_bound_s=1.0,
        matmul_bound_s=0.5,
        vector_bound_s=0.1,
        coll_bound_s=0.4,
        latency_assumed_s=0.0,
        envelope_floor_s=1.0,
        link_load=LinkCutLoad(d2d_bytes=1.0),
    )
    tie_fl = replace(base_fl, chain_s=0.3, link_load=LinkCutLoad(d2d_bytes=2.0))
    merged = _merge_stage_floors([base_fl, tie_fl], reduce="max")
    assert merged == step._merge_balanced_pp_stage_floors([base_fl, tie_fl])
    assert merged.link_load == tie_fl.link_load


def test_host_table_convert_token_allowlist() -> None:
    """Verify narrowed modules_to_convert allowlist and expanded denylist."""
    allowed_entries = (
        "ple",
        "ple_embedding",
        "ngram_embedding",
        "engram",
        "model.layers.0.ple.proj",
    )
    rejected_entries = (
        "x.ngram.y",
        "x.per_layer.y",
        "model.layers.0.per_layer_embedding",
        "x.attn.ple",
        "model.layers.0.linear_attn.ple_embedding",
        "model.layers.0.self_attn.engram",
        "model.layers.0.mlp.engram",
        "model.layers.0.experts.ple",
        "lm_head.ple",
        "embed_tokens.ple",
        "",
        ".",
        "model.layers.0.norm",
    )
    for entry in allowed_entries:
        validate_quant_config_mapping(
            {"quant_method": "fp8", "modules_to_convert": [entry]}
        )
    for entry in rejected_entries:
        with pytest.raises(ValueError, match="modules_to_convert"):
            validate_quant_config_mapping(
                {"quant_method": "fp8", "modules_to_convert": [entry]}
            )
    glm_base = load_locked_config("glm_5_2_fp8.json")
    bad_qcfg = {
        "quant_method": "fp8",
        "modules_to_convert": ["model.layers.0.per_layer_embedding"],
    }
    audit = rf.audit_hf_config({**glm_base, "quantization_config": bad_qcfg})
    assert audit.onboarding_tier == "tier1_config_needed"
    assert any("modules_to_convert" in reason for reason in audit.blocking_reasons)
