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
"""Compacted unit tests for CED pipeline execution and prefill-draft roofline mode."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace

import pytest

from tests.roofline.conftest import (
    FIXTURES_DIR,
    load_locked_config,
    make_scenario,
)
from vllm_torchtpu import roofline as rf
from vllm_torchtpu.roofline import cli, emit, modules, occupancy, partition, step
from vllm_torchtpu.roofline.collectives import LinkCutLoad, eval_link_subset_bound_s
from vllm_torchtpu.roofline.constants import (
    ACTIVATION_BYTES_BF16,
    BF16_BYTES,
    CSA2_INDEX_RECORD_BYTES,
    FP8_BYTES,
    MXFP4_BYTES,
)
from vllm_torchtpu.roofline.crossover import (
    _build_mixed_kv_geometry,
    _build_solve_context_for_crossover,
    _KvLookupOptions,
    _KvPartsLookup,
)
from vllm_torchtpu.roofline.crossover import (
    _eval_one_mixed_meta as eval_one_mixed_meta,
)
from vllm_torchtpu.roofline.crossover import (
    _pcie_offload_slopes as pcie_offload_slopes,
)
from vllm_torchtpu.roofline.crossover import (
    _setup_crossover_sweep as setup_crossover_sweep,
)
from vllm_torchtpu.roofline.geometry import (
    DraftSpec,
    HostTableSpec,
    SparseAttnSpec,
    balanced_pp_stage_ranges,
    slice_geometry_layers,
)
from vllm_torchtpu.roofline.geometry import (
    balanced_pp_stage_ranges as geom_balanced_pp_stage_ranges,
)
from vllm_torchtpu.roofline.modules import _ced_replay_shape
from vllm_torchtpu.roofline.partition import (
    _merge_stage_floors,
    combine_modules,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.partition import (
    balanced_pp_stage_ranges as part_balanced_pp_stage_ranges,
)
from vllm_torchtpu.roofline.solver import (
    _build_prefill_option,
    _context_to_bound_input,
    _disagg_capacity_work_bound,
    _eval_chunk_step_floor_for_count,
    _eval_pp_bound_decode_cycle,
    _eval_pp_decode_floor_times,
    _eval_unpadded_prefill_buckets_with_pcie,
    _mixed_capacity_work_bound,
    _pp_chunk_interval_lower_bound,
    _PpDecodeQuery,
    _prefill_unit_capacity_rate,
    _SolveContext,
)
from vllm_torchtpu.roofline.step import (
    UnpaddedFloorOptions,
    _eval_unpadded_modules,
    unpadded_strict_resource_buckets_with_pcie,
)
from vllm_torchtpu.roofline.step import (
    _eval_balanced_pp_stages as eval_balanced_pp_stages,
)
from vllm_torchtpu.roofline.step import (
    _merge_balanced_pp_stage_floors as merge_balanced_pp_stage_floors,
)
from vllm_torchtpu.roofline.step import (
    _rank_ced_stage as rank_ced_stage,
)

_CSA2_SWA_BYTES = 1024.0
_HOST_TABLE_L0_ELEMS = 10_000_000
_RED_CSA2_LAYERS = 40
_RED_CSA2_SW = 128
_RED_CSA2_KV_SOURCES = (9, 19, 29, 39)
_RED_CSA2_IDX_SOURCES = (4, 9, 14, 19, 24, 29, 34, 39)
_RED_TOL = 1e-6
_BOUND_REL_TOL = 1e-9
_ABS_TOL = 1e-15
_W2_DS_KV_SOURCES = (2, 8, 14, 20)
_W2_DS_IDX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
_W2_DS_ISL = 8192
_W2_DS_OSL = 512
_W2_DS_DRAFT_LAYERS = 3
_W2_DS_DRAFT_EXPERTS = 128
_W2_DS_DRAFT_TOPK = 3
_W2_DS_DRAFT_BLOCK = 5
_W2_DS_DRAFT_FC_MULT = 3
_MARKOV_RANK = 256
_MARKOV_SPEC_K = 7
_PREFILL_8K = 8192
_PREFILL_4K = 4096
_PREFILL_2K = 2048
_CED_WINDOW = 1024
_LARGE_VOCAB = 131_072
_CED_STAGE0_H2D = 16_000_000.0
_OFFLOAD_GB = 64.0
_HALF_HIT = 0.5
_PCP_EIGHT = 8
_SCALE_REL_TOL = 0.05


def _base_msa_geometry() -> rf.ModelGeometry:
    """Build a compact MSA geometry mirroring 4-KV-head sparse attention."""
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
    """Build a compact CSA2 geometry with o_lora_rank, SWA, and CED boundary."""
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


def _red_csa2_40_geometry(*, ced_post_only: bool = False) -> rf.ModelGeometry:
    """Build a 40-layer synthetic CSA2 geometry matching DeepSeek-V4.1 structure."""
    sparse = SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=_RED_CSA2_KV_SOURCES,
        index_source_layer_ids=_RED_CSA2_IDX_SOURCES,
        candidate_scan_cap=16384,
        index_record_bytes=CSA2_INDEX_RECORD_BYTES,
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


def _csa2_host_table_40_geometry() -> rf.ModelGeometry:
    """Build a 40-layer CSA2 geometry with stage-0/14 host tables."""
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


def _dsv41_shaped_engram_dspark_geometry() -> rf.ModelGeometry:
    """Build a DeepSeek-V4.1-shaped CSA2 + Engram + DSpark geometry."""
    base = _csa2_host_table_40_geometry()
    assert base.sparse_attn is not None
    sparse = replace(
        base.sparse_attn,
        kv_source_layer_ids=_W2_DS_KV_SOURCES,
        index_source_layer_ids=_W2_DS_IDX_SOURCES,
    )
    draft = DraftSpec(
        kind="dspark",
        num_layers=_W2_DS_DRAFT_LAYERS,
        layer_kind="csa2",
        num_experts=_W2_DS_DRAFT_EXPERTS,
        top_k=_W2_DS_DRAFT_TOPK,
        moe_inter=base.moe_inter,
        shared_inter=base.shared_inter,
        block_size=_W2_DS_DRAFT_BLOCK,
        fc_in_mult=_W2_DS_DRAFT_FC_MULT,
        markov_rank=_MARKOV_RANK,
        sliding_window=_RED_CSA2_SW,
    )
    return replace(base, sparse_attn=sparse, draft=draft)


def _solve_ctx_for_test(
    geom: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    scen: rf.TrafficScenario,
) -> _SolveContext:
    """Construct a compact _SolveContext for pure-physics PP/capacity checks."""
    return _build_solve_context_for_crossover((geom, dtypes, chip), scen, (), {})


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
        mods = rf.pass_costs(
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
            handoff_shape = modules._stage_handoff_shape(stage_geom, shape)
            filtered.extend(
                modules._pp_handoff_mods(stage_geom, chip, parallel, handoff_shape)
            )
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
    return _merge_stage_floors(stages, reduce="sum" if reduce == "sum" else "max")


def test_ced_prefill_replay_window_floor_soundness_and_pp_conservation() -> None:
    """Verify CED replay window lowers long-prefill floor and slices cleanly on PP."""
    geom = _base_csa2_geometry()
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=rf.MXFP8_BYTES, w_expert=MXFP4_BYTES)
    par = rf.Parallel(tp=8, moe="ep", ep=8)
    opts = rf.FloorOptions(dtypes=dtypes)

    dec_full = rf.step_floor(
        geom, chip, par, rf.StepShape(batch=4, context=2048, execution="full"), opts
    )
    dec_ced = rf.step_floor(
        geom, chip, par, rf.StepShape(batch=4, context=2048, execution="ced"), opts
    )
    assert dec_ced.hard_floor_s == pytest.approx(dec_full.hard_floor_s)

    pre_full = rf.step_floor(
        geom,
        chip,
        par,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="full"
        ),
        opts,
    )
    pre_ced = rf.step_floor(
        geom,
        chip,
        par,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="ced"
        ),
        opts,
    )
    assert 0.0 < pre_ced.hard_floor_s < pre_full.hard_floor_s
    assert pre_ced.serial_estimate_s < pre_full.serial_estimate_s

    stage0 = stage_slice_geometry(geom, 0, 2)
    stage1 = stage_slice_geometry(geom, 2, 4)
    assert stage0.sparse_attn is not None
    assert stage1.sparse_attn is not None
    assert stage0.sparse_attn.ced_post_only is False
    assert stage1.sparse_attn.ced_post_only is True
    ced_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="ced"
    )
    assert (
        rf.step_floor(stage1, chip, par, ced_shape, opts).matmul_bound_s
        < rf.step_floor(stage0, chip, par, ced_shape, opts).matmul_bound_s
    )

    ced_names = [m.name for m in rf.pass_costs(geom, par, ced_shape, dtypes, chip=chip)]
    assert len(ced_names) == len(set(ced_names))
    hbm_s, _, _, _ = rf.unpadded_strict_resource_buckets(
        geom,
        chip,
        par,
        ced_shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True),
    )
    replay_toks = geom.sliding_window
    pre_kv = (
        float(_PREFILL_8K) * float(geom.head_dim + geom.qk_rope_head_dim) * FP8_BYTES
        + 2.0 * float(_PREFILL_8K) * _CSA2_SWA_BYTES
        + float(_PREFILL_8K) * CSA2_INDEX_RECORD_BYTES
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
    geom = replace(
        _base_csa2_geometry(), sliding_window=_CED_WINDOW, vocab=_LARGE_VOCAB
    )
    par_pp2 = rf.Parallel(tp=2, pp=2, ranks_per_chip=chip.cores_per_chip)
    scen = replace(
        make_scenario("pp2-ced", isl=_PREFILL_4K, osl=256, concurrencies=(1,)),
        execution="ced",
    )
    solve_ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    bound_in = _context_to_bound_input(solve_ctx, topo, par_pp2)
    hbm_b, mm_b, vec_b, link_b, pcie_b = _eval_unpadded_prefill_buckets_with_pcie(
        bound_in, par_pp2, topo, zero_weights=True
    )
    coll_b = eval_link_subset_bound_s(link_b, chip, topo)
    est_sf = rf.step_floor(
        geom,
        chip,
        par_pp2,
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=scen.isl, execution="ced"),
        step.FloorOptions(dtypes=dtypes, topology=topo),
    )
    assert max(hbm_b, mm_b, vec_b, coll_b, pcie_b) <= est_sf.serial_estimate_s

    plan = rf.solve_serving_plan(
        geom,
        dtypes,
        chip,
        scen,
        rf.SolveOptions(mode="mixed", topologies=(topo,), compute_crossovers=False),
    )
    pp_cands = [pt for pt in plan.candidates if pt.decode_pool.pp > 1]
    assert pp_cands
    for pt in pp_cands:
        assert pt.bound_ttft_ms <= pt.envelope_ttft_ms
        assert pt.envelope_ttft_ms <= pt.est_ttft_ms


def test_ced_pp_stage_bounds_boundary_handoff_cached_swa_and_full_hit() -> None:
    """Verify PP CED stage max, boundary handoff, cached SWA, and full hit."""
    geom = replace(_base_csa2_geometry(), sliding_window=_CED_WINDOW)
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    par_pp2, par1 = rf.Parallel(tp=4, pp=2), rf.Parallel(tp=4, pp=1)
    stage0 = stage_slice_geometry(geom, 0, 2)
    stage1 = stage_slice_geometry(geom, 2, 4)

    ced_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=_PREFILL_4K,
        prefix_hit_rate=0.0,
        execution="ced",
    )
    with pytest.raises(ValueError, match="step_floor"):
        rf.pass_costs(geom, par_pp2, ced_shape, dtypes, chip=chip)
    mods_pp2 = {
        m.name: m
        for m in step.step_floor(
            geom,
            chip,
            par_pp2,
            ced_shape,
            rf.FloorOptions(dtypes=dtypes, topology=topo),
        ).modules
    }
    mods_s0 = {
        m.name: m
        for m in step.step_floor(
            stage0, chip, par1, ced_shape, rf.FloorOptions(dtypes=dtypes, topology=topo)
        ).modules
    }
    assert mods_pp2["mla"].fp8_flops == pytest.approx(mods_s0["mla"].fp8_flops)

    scen_ced = replace(
        make_scenario("ced-pp", isl=_PREFILL_4K, osl=64, concurrencies=(8,)),
        execution="ced",
    )
    bound_in = _context_to_bound_input(
        _solve_ctx_for_test(geom, dtypes, chip, scen_ced), topo, par_pp2
    )
    _, mm_ced_pp, _, _, _ = _eval_unpadded_prefill_buckets_with_pcie(
        bound_in, par_pp2, topo, zero_weights=False, pp_part=(2, 2)
    )
    _, mm_s0, _, _ = step.unpadded_strict_resource_buckets(
        stage0,
        chip,
        par1,
        replace(ced_shape, rows_per_seq=1),
        UnpaddedFloorOptions(
            dtypes=dtypes, topology=topo, include_embed=True, include_lm_head=False
        ),
    )
    _, mm_s1, _, _ = step.unpadded_strict_resource_buckets(
        stage1,
        chip,
        par1,
        replace(ced_shape, rows_per_seq=1),
        UnpaddedFloorOptions(
            dtypes=dtypes, topology=topo, include_embed=False, include_lm_head=True
        ),
    )
    assert mm_ced_pp == pytest.approx(max(mm_s0, mm_s1))
    assert _eval_unpadded_prefill_buckets_with_pcie(
        bound_in, par_pp2, topo, zero_weights=False
    )[1] == pytest.approx(
        step.unpadded_strict_resource_buckets(
            geom,
            chip,
            par1,
            replace(ced_shape, rows_per_seq=1),
            UnpaddedFloorOptions(dtypes=dtypes, topology=topo),
        )[1]
        / float(par_pp2.pp)
    )

    fl_pp2 = scale_pp_stage_floor(
        geom,
        chip,
        par_pp2,
        (ced_shape, rf.FloorOptions(dtypes=dtypes, topology=topo)),
        (2, 2),
    )
    handoffs = [
        c.payload for m in fl_pp2.modules for c in m.collectives if c.name == "pp_p2p"
    ]
    assert handoffs
    assert handoffs[0] == pytest.approx(
        float(_CED_WINDOW * geom.hidden * geom.hc_mult) * BF16_BYTES
    )

    half_ced = replace(ced_shape, prefix_hit_rate=_HALF_HIT)
    half_ref = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=_PREFILL_2K,
        prefix_hit_rate=_HALF_HIT,
        execution="full",
    )
    m_ced = {
        m.name: m for m in rf.pass_costs(stage1, par1, half_ced, dtypes, chip=chip)
    }["mla"]
    m_ref = {
        m.name: m for m in rf.pass_costs(stage1, par1, half_ref, dtypes, chip=chip)
    }["mla"]
    assert m_ced.bf16_flops == pytest.approx(m_ref.bf16_flops)

    m_full = {
        m.name: m
        for m in rf.pass_costs(
            stage1, par1, replace(half_ced, prefix_hit_rate=1.0), dtypes, chip=chip
        )
    }["mla"]
    assert m_full.bf16_flops > 0.0
    assert m_full.fp8_flops > 0.0


@pytest.mark.parametrize(
    ("prefill_toks", "hit_rate", "reduce_mode"),
    list(itertools.product((512, 4096), (0.0, 0.5), ("sum", "max"))),
)
def test_ced_handoff_pp_stage_cache_avoids_stage_collision(
    prefill_toks: int,
    hit_rate: float,
    reduce_mode: str,
) -> None:
    """Verify PP stage cache keys keep CED handoff boundaries distinct."""
    num_layers_val, ced_boundary_val, pp_degree, stage_layers, sw_val = (
        40,
        16,
        10,
        4,
        128,
    )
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
    assert cached.ici_s == pytest.approx(direct.ici_s)
    assert cached.serial_estimate_s == pytest.approx(direct.serial_estimate_s)


def test_ced_replay_shape_never_undercharges_inside_window() -> None:
    """Verify CED replay never undercharges inside window or 1-ULP round."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ranks_per_chip=chip.cores_per_chip)
    sw_val = 128
    geom = replace(_base_csa2_geometry(), sliding_window=sw_val)
    for prefill_toks, hit_rate in itertools.product(
        (1, 64, 128, 129, 256, 512), (0.0, 0.5, 0.75, 0.95, 1.0)
    ):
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
        if cached <= sw_val and raw_uncached <= sw_val:
            assert step.step_floor(
                geom, chip, par, sh_ced, step.FloorOptions(dtypes=dtypes)
            ).serial_estimate_s == pytest.approx(
                step.step_floor(
                    geom, chip, par, sh_full, step.FloorOptions(dtypes=dtypes)
                ).serial_estimate_s
            )

    assert geom.sparse_attn is not None
    geom_post = replace(geom, sparse_attn=replace(geom.sparse_attn, ced_post_only=True))
    mla_ref = next(
        m
        for m in step.step_floor(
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
        ).modules
        if m.name == "mla"
    )
    for over_toks in (sw_val + 1, sw_val * 2, sw_val * 4):
        mla_over = next(
            m
            for m in step.step_floor(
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
            ).modules
            if m.name == "mla"
        )
        assert mla_over.fp8_flops == pytest.approx(mla_ref.fp8_flops)


@pytest.mark.parametrize("pp", [2, 4])
def test_step_floor_ced_pp_parity_p2p_and_short_prefill_noop(pp: int) -> None:
    """Verify step_floor(pp>1, ced) matches stage floor, pp_p2p, and short noop."""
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
    par = rf.Parallel(tp=4, pp=pp, ep=4, moe="ep")
    long_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="ced"
    )
    sf_direct = step.step_floor(geom, chip, par, long_shape, opts)
    sf_stage = scale_pp_stage_floor(
        geom, chip, par, (long_shape, opts), (geom.num_layers // pp,) * pp, reduce="max"
    )
    assert sf_direct.hard_floor_s == pytest.approx(sf_stage.hard_floor_s, rel=_RED_TOL)
    assert sf_direct.coll_bound_s == pytest.approx(sf_stage.coll_bound_s, rel=_RED_TOL)

    stress_par = rf.Parallel(tp=8, pp=4, pcp=2, ep=8, moe="ep")
    stress_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=1000,
        prefix_hit_rate=0.9,
        execution="ced",
    )
    with pytest.raises(ValueError, match="step_floor"):
        rf.pass_costs(geom, stress_par, stress_shape, dt, chip=chip)
    pc_fl = step.step_floor(geom, chip, stress_par, stress_shape, opts)
    assert any(
        c.name == "pp_p2p" and c.kind == "p2p"
        for m in pc_fl.modules
        for c in m.collectives
    )
    st_fl = scale_pp_stage_floor(
        geom, chip, stress_par, (stress_shape, opts), (2, 2, 2, 2), reduce="max"
    )
    assert pc_fl.hard_floor_s == pytest.approx(st_fl.hard_floor_s, rel=_RED_TOL)

    short_ced = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=64, execution="ced"
    )
    assert step.step_floor(geom, chip, par, short_ced, opts).hard_floor_s == (
        pytest.approx(
            step.step_floor(
                geom, chip, par, replace(short_ced, execution="full"), opts
            ).hard_floor_s,
            rel=_BOUND_REL_TOL,
        )
    )


@pytest.mark.parametrize("hit_rate", [1.0, 0.9999])
def test_ced_replay_hit_one_never_exceeds_full(hit_rate: float) -> None:
    """Verify CED replay never inflates hit=1.0 or fractional uncached unpadded work."""
    chip = rf.CHIPS["tpu7x"]
    geom = _red_csa2_40_geometry()
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    opts = UnpaddedFloorOptions(dtypes=dt, zero_weights=False)
    sh_ced = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=_PREFILL_8K,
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
    expected_replay = (
        geom.sliding_window if hit_rate == 1.0 else geom.sliding_window + 1
    )
    assert replay.prefill_tokens == expected_replay
    if hit_rate == 1.0:
        assert replay.prefix_hit_rate == pytest.approx(1.0)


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

    no_bound_opts = replace(opts, include_embed=False, include_lm_head=False)
    sh_b = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=512, execution="ced"
    )
    h_nb, m_nb, v_nb, _, _ = unpadded_strict_resource_buckets_with_pcie(
        geom, chip, par, sh_b, no_bound_opts
    )
    h_nb_f, m_nb_f, v_nb_f, _, _ = unpadded_strict_resource_buckets_with_pcie(
        geom, chip, par, replace(sh_b, execution="full"), no_bound_opts
    )
    h_s0_nb, m_s0_nb, v_s0_nb, _, _ = unpadded_strict_resource_buckets_with_pcie(
        stage0, chip, replace(par, pp=1), sh_b, no_bound_opts
    )
    assert h_nb == pytest.approx(min(h_s0_nb, h_nb_f), rel=_RED_TOL)
    assert m_nb == pytest.approx(min(m_s0_nb, m_nb_f), rel=_RED_TOL)
    assert v_nb == pytest.approx(min(v_s0_nb, v_nb_f), rel=_RED_TOL)


@pytest.mark.parametrize("pp", [2, 4, 8])
def test_unpadded_ced_pp_host_tables_never_exceeds_full(pp: int) -> None:
    """Verify unpadded CED <= full across PP/hit/zero_weights and num_layers < pp."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    geom = _csa2_host_table_40_geometry()
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    tol = 1.0 + _BOUND_REL_TOL
    par = rf.Parallel(tp=max(1, 8 // pp), pp=pp, ranks_per_chip=2)
    for zero_weights, (hit, prefill_tokens) in itertools.product(
        (False, True), ((0.0, 4096), (0.5, 4096), (0.9999, 65536), (1.0, 65536))
    ):
        opts = UnpaddedFloorOptions(
            dtypes=dtypes, topology=topo, zero_weights=zero_weights
        )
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
        assert ch <= fh * tol + _ABS_TOL
        assert cm <= fm * tol + _ABS_TOL
        assert cv <= fv * tol + _ABS_TOL
        assert cp <= fp * tol + _ABS_TOL
        assert eval_link_subset_bound_s(cload, chip, topo) <= (
            eval_link_subset_bound_s(fload, chip, topo) * tol + _ABS_TOL
        )

    tiny_geom = slice_geometry_layers(geom, 0, 2)
    assert tiny_geom.sparse_attn is not None
    tiny_geom = replace(
        tiny_geom,
        sparse_attn=replace(tiny_geom.sparse_attn, ced_boundary=0, ced_post_only=True),
    )
    mods_tiny, zero_tiny, _, _ = _eval_unpadded_modules(
        tiny_geom,
        chip,
        rf.Parallel(tp=2, pp=4, ranks_per_chip=2),
        rf.StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=_PREFILL_4K,
            execution="ced",
        ),
        UnpaddedFloorOptions(
            dtypes=dtypes,
            topology=topo,
            zero_weights=True,
            include_embed=False,
            include_lm_head=True,
        ),
    )
    assert any(mod.name == "lm_head" for mod in mods_tiny)
    assert "lm_head" in zero_tiny


def test_pp_chunk_interval_lb_passes_ced_and_solver_paths() -> None:
    """Verify _pp_chunk_interval_lower_bound and solver CED/residency propagation."""
    chip = rf.CHIPS["tpu7x"]
    topo2 = rf.TOPOLOGIES["2x2x2"]
    geom = _red_csa2_40_geometry(ced_post_only=True)
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par4 = rf.Parallel(tp=4, pp=4, ep=4, moe="ep")
    scenario = replace(
        make_scenario("d9-ced", isl=65536, osl=1024, prefix_hit_rate=0.0),
        execution="ced",
        host_table_residency="auto",
    )
    ctx = _solve_ctx_for_test(geom, dt, chip, scenario)
    lo, hi = 16, 32
    lb_ttft, lb_hard = _pp_chunk_interval_lower_bound(ctx, (topo2, par4), 0.0, (lo, hi))
    t_est, t_hard = [], []
    for n_chunks in range(lo, hi + 1):
        fl = _eval_chunk_step_floor_for_count(ctx, topo2, par4, (0.0, n_chunks))
        scale = float(n_chunks + par4.pp - 1)
        t_est.append(scale * fl.serial_estimate_s)
        t_hard.append(scale * fl.hard_floor_s)
    assert lb_ttft <= min(t_est) * (1.0 + _RED_TOL)
    assert lb_hard <= min(t_hard) * (1.0 + _RED_TOL)

    topo1 = rf.TOPOLOGIES["2x2x1"]
    tbl = HostTableSpec(
        name="engram_h4",
        layer_ids=(0, 1, 2, 3),
        elem_count=_HOST_TABLE_L0_ELEMS,
        h2d_bytes_per_tok=_CED_STAGE0_H2D,
        shard_axis="dp_local",
        default_hbm_resident=False,
    )
    geom_h = replace(_base_csa2_geometry(), host_tables=(tbl,))
    dt_h = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    for pp_deg, residency in itertools.product((1, 2), ("host", "hbm")):
        sc_er = replace(
            make_scenario(
                f"er-{pp_deg}-{residency}", isl=_PREFILL_4K, osl=128, accept_len=2.0
            ),
            execution="ced",
            host_table_residency=residency,
        )
        er_ctx = _solve_ctx_for_test(geom_h, dt_h, chip, sc_er)
        par_er = rf.Parallel(tp=2, pp=pp_deg, ranks_per_chip=chip.cores_per_chip)
        dec_serial, dec_hard, _, dec_times = _eval_pp_decode_floor_times(
            er_ctx, _PpDecodeQuery(topo1, par_er, 4)
        )
        dec_cycle = _eval_pp_bound_decode_cycle(
            _context_to_bound_input(er_ctx, topo1, par_er), 4
        )
        assert dec_serial > 0.0
        assert dec_hard > 0.0
        if residency == "host":
            assert dec_cycle.pcie_s > 0.0
            assert dec_times.binding == "pcie"
        else:
            assert dec_cycle.pcie_s == 0.0
            assert dec_times.binding != "pcie"
        assert step.step_floor(
            geom_h,
            chip,
            par_er,
            rf.StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=sc_er.isl,
                execution="ced",
                host_table_residency=residency,
            ),
            rf.FloorOptions(dtypes=dt_h, topology=topo1),
        ).serial_estimate_s < (
            step.step_floor(
                geom_h,
                chip,
                par_er,
                rf.StepShape(
                    batch=0,
                    rows_per_seq=0,
                    prefill_tokens=sc_er.isl,
                    execution="full",
                    host_table_residency=residency,
                ),
                rf.FloorOptions(dtypes=dt_h, topology=topo1),
            ).serial_estimate_s
        )


def test_pp_ced_solve_serving_plan_capacity_ge_full() -> None:
    """Verify PP>1 CED never yields lower capacity or floor rate than full."""
    assert part_balanced_pp_stage_ranges is geom_balanced_pp_stage_ranges
    assert balanced_pp_stage_ranges is geom_balanced_pp_stage_ranges
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    geom = _dsv41_shaped_engram_dspark_geometry()
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)

    for pp, osl in itertools.product((2, 4), (1, _W2_DS_OSL)):
        par = rf.Parallel(
            tp=topo.num_cores // pp, pp=pp, ranks_per_chip=chip.cores_per_chip
        )
        sc_full = replace(
            make_scenario("pp-full", isl=_W2_DS_ISL, osl=osl, concurrencies=(1,)),
            execution="full",
        )
        sc_ced = replace(sc_full, name="pp-ced", execution="ced")
        cap_full = rf.pool_capacity_bound(
            geom, dtypes, chip, sc_full, decode_par=par, decode_topo=topo
        )
        cap_ced = rf.pool_capacity_bound(
            geom, dtypes, chip, sc_ced, decode_par=par, decode_topo=topo
        )
        assert cap_ced >= cap_full * (1.0 - _BOUND_REL_TOL)

    sc_plan_full = replace(
        make_scenario(
            "solve-full", isl=_W2_DS_ISL, osl=_W2_DS_OSL, concurrencies=(16,)
        ),
        execution="full",
    )
    solve_opts = rf.SolveOptions(
        mode="mixed",
        max_chips=topo.num_chips,
        topologies=(topo,),
        compute_crossovers=False,
    )
    plan_full = rf.solve_serving_plan(geom, dtypes, chip, sc_plan_full, solve_opts)
    plan_ced = rf.solve_serving_plan(
        geom,
        dtypes,
        chip,
        replace(sc_plan_full, name="solve-ced", execution="ced"),
        solve_opts,
    )
    full_by_key = {
        (
            pt.concurrency,
            pt.decode_pool.tp,
            pt.decode_pool.pp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.kv_split,
            pt.decode_pool.residual,
        ): pt
        for pt in plan_full.candidates
        if pt.decode_pool.pp > 1
    }
    assert full_by_key
    for pt_ced in plan_ced.candidates:
        if pt_ced.decode_pool.pp <= 1:
            continue
        assert pt_ced.floor_request_rate_qps >= pt_ced.request_rate_qps - _BOUND_REL_TOL
        key = (
            pt_ced.concurrency,
            pt_ced.decode_pool.tp,
            pt_ced.decode_pool.pp,
            pt_ced.decode_pool.dp,
            pt_ced.decode_pool.ep,
            pt_ced.decode_pool.kv_split,
            pt_ced.decode_pool.residual,
        )
        pt_full = full_by_key.get(key)
        if pt_full is not None:
            assert (
                pt_ced.floor_output_throughput_per_chip
                >= pt_full.floor_output_throughput_per_chip * (1.0 - _BOUND_REL_TOL)
            )


def test_prefill_draft_buckets_nvfp4_mtp_and_hull() -> None:
    """Verify prefill_draft buckets, NVFP4 MTP weights, multi-layer invariance, hull."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=BF16_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    geom_dspark = replace(
        _base_msa_geometry(),
        draft=DraftSpec(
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
        opts = UnpaddedFloorOptions(dtypes=dtypes, zero_weights=zero_w)
        b_off = rf.unpadded_strict_resource_buckets(
            geom_dspark, chip, par, shape_off, opts
        )
        b_on = rf.unpadded_strict_resource_buckets(
            geom_dspark, chip, par, shape_on, opts
        )
        assert b_on[0] > b_off[0]
        assert b_on[1] > b_off[1]

    # NVFP4 BF16 MTP pricing on step_floor and unpadded buckets.
    q4_cfg = load_locked_config("qwen3_5_397b_nvfp4.json")
    q4_geom = rf.from_hf_config(q4_cfg)
    q4_dt = rf.dtypes_from_hf_config(q4_cfg)
    same_dt = replace(q4_dt, w_mtp=q4_dt.w_expert)
    topo = rf.TOPOLOGIES["2x2x1"]
    q4_par = rf.Parallel(tp=topo.num_cores, ep=topo.num_cores)
    q4_sh = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=_PREFILL_4K,
        prefill_draft=True,
    )
    fl_w = rf.step_floor(
        q4_geom, chip, q4_par, q4_sh, rf.FloorOptions(dtypes=q4_dt, topology=topo)
    )
    fl_n = rf.step_floor(
        q4_geom, chip, q4_par, q4_sh, rf.FloorOptions(dtypes=same_dt, topology=topo)
    )
    assert fl_w.hbm_s > fl_n.hbm_s
    assert fl_w.matmul_s > fl_n.matmul_s
    u_w = rf.unpadded_strict_resource_buckets(
        q4_geom,
        chip,
        q4_par,
        q4_sh,
        UnpaddedFloorOptions(dtypes=q4_dt, zero_weights=False),
    )
    u_n = rf.unpadded_strict_resource_buckets(
        q4_geom,
        chip,
        q4_par,
        q4_sh,
        UnpaddedFloorOptions(dtypes=same_dt, zero_weights=False),
    )
    assert u_w[0] > u_n[0]
    assert u_w[1] > u_n[1]

    # Multi-layer MTP runs 1 layer + 1 FC in prefill_draft; empirical hull clamps.
    mtp_base = replace(_base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4)
    g1 = replace(
        mtp_base,
        draft=DraftSpec(
            kind="mtp",
            num_layers=1,
            layer_kind="full_attention",
            dense_inter=512,
            fc_in_mult=2,
        ),
    )
    for n_mtp in (2, 4):
        gn = replace(g1, draft=replace(g1.draft, num_layers=n_mtp))
        assert step.step_floor(
            gn, chip, par, shape_on, rf.FloorOptions(dtypes=dtypes)
        ).serial_estimate_s == (
            pytest.approx(
                step.step_floor(
                    g1, chip, par, shape_on, rf.FloorOptions(dtypes=dtypes)
                ).serial_estimate_s
            )
        )
    hull = occupancy.ExpertActivationModel(
        regime="empirical_hull",
        decode_token_grid=(1, 4, 16),
        decode_active_experts=(16.0, 16.0, 16.0),
        prefill_token_grid=(16, 128),
        prefill_active_experts=(16.0, 16.0),
    )
    pref_fl = rf.step_floor(
        replace(
            _base_csa2_geometry(),
            sliding_window=0,
            draft=DraftSpec(
                kind="mtp",
                num_layers=1,
                layer_kind="full_attention",
                num_experts=8,
                top_k=2,
                moe_inter=256,
                fc_in_mult=2,
            ),
        ),
        chip,
        rf.Parallel(tp=2, moe="ep", ep=2),
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=16, prefill_draft=True),
        rf.FloorOptions(
            dtypes=rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES),
            activation_model=hull,
        ),
    )
    assert pref_fl.hard_floor_s <= pref_fl.envelope_floor_s <= pref_fl.serial_estimate_s


def test_prefill_draft_unpadded_capacity_stays_finite_for_short_isl() -> None:
    """Verify unpadded strict prefill_draft stays finite when isl < pcp."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=DraftSpec(
            kind="dspark", num_layers=1, layer_kind="full_attention", fc_in_mult=2
        ),
    )
    par_pcp2 = rf.Parallel(tp=4, pcp=2, ranks_per_chip=chip.cores_per_chip)
    opts = UnpaddedFloorOptions(dtypes=dtypes, topology=topo, zero_weights=True)
    short_shape = rf.StepShape(
        batch=0, rows_per_seq=1, context=0, prefill_tokens=1, prefill_draft=True
    )
    mods_short, _, _, _ = _eval_unpadded_modules(
        geom, chip, par_pcp2, short_shape, opts
    )
    draft_fc = next(m for m in mods_short if m.name == "draft_fc")
    assert (draft_fc.strict_fp8_flops + draft_fc.strict_bf16_flops) > 0.0
    assert (
        rf.unpadded_strict_resource_buckets(geom, chip, par_pcp2, short_shape, opts)[1]
        > rf.unpadded_strict_resource_buckets(
            geom, chip, par_pcp2, replace(short_shape, prefill_draft=False), opts
        )[1]
    )

    scen = replace(
        make_scenario("short-isl-pd", isl=1, osl=1, accept_len=2.0, concurrencies=(1,)),
        spec_tokens=3,
        prefill_draft=True,
    )
    bound_in = _context_to_bound_input(
        _solve_ctx_for_test(geom, dtypes, chip, scen), topo, par_pcp2
    )
    assert math.isfinite(_mixed_capacity_work_bound(bound_in, 1, instances=1))

    par_pcp8 = rf.Parallel(tp=1, pcp=_PCP_EIGHT, ranks_per_chip=chip.cores_per_chip)
    sh1_off = replace(short_shape, prefill_tokens=1, prefill_draft=False)
    sh1_on = replace(short_shape, prefill_tokens=1, prefill_draft=True)
    sh8_off = replace(short_shape, prefill_tokens=_PCP_EIGHT, prefill_draft=False)
    sh8_on = replace(short_shape, prefill_tokens=_PCP_EIGHT, prefill_draft=True)
    inc1 = (
        rf.unpadded_strict_resource_buckets(geom, chip, par_pcp8, sh1_on, opts)[1]
        - rf.unpadded_strict_resource_buckets(geom, chip, par_pcp8, sh1_off, opts)[1]
    )
    inc8 = (
        rf.unpadded_strict_resource_buckets(geom, chip, par_pcp8, sh8_on, opts)[1]
        - rf.unpadded_strict_resource_buckets(geom, chip, par_pcp8, sh8_off, opts)[1]
    )
    assert inc8 > inc1 > 0.0
    m1, _, _, _ = _eval_unpadded_modules(geom, chip, par_pcp8, sh1_on, opts)
    m8, _, _, _ = _eval_unpadded_modules(geom, chip, par_pcp8, sh8_on, opts)
    fc1 = next(m for m in m1 if m.name == "draft_fc")
    fc8 = next(m for m in m8 if m.name == "draft_fc")
    assert (fc1.strict_fp8_flops + fc1.strict_bf16_flops) == pytest.approx(
        (fc8.strict_fp8_flops + fc8.strict_bf16_flops) / float(_PCP_EIGHT), rel=_RED_TOL
    )
    lm_s = (
        next(m for m in m1 if m.name == "draft_lm_head").strict_bf16_flops
        / chip.bf16_flops
    )
    assert (inc1 - lm_s) == pytest.approx(
        (inc8 - lm_s) / float(_PCP_EIGHT), rel=_SCALE_REL_TOL
    )


def test_prefill_draft_spec_k_gate_ced_and_warning() -> None:
    """Verify spec_k=0 gate, PREFILL_DRAFT_NO_SPEC warning, and CED replay slice."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par_tp8 = rf.Parallel(tp=8, ranks_per_chip=chip.cores_per_chip)
    geom = replace(
        _base_csa2_geometry(),
        sliding_window=256,
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="full_attention",
            dense_inter=1024,
            block_size=4,
        ),
    )
    sc_off = replace(
        make_scenario(
            "al1-off",
            isl=_PREFILL_4K,
            osl=128,
            prefix_hit_rate=_HALF_HIT,
            concurrencies=(4,),
        ),
        prefill_draft=False,
    )
    sc_on = replace(sc_off, name="al1-on", prefill_draft=True)
    assert rf.bound_ttft_ms(
        geom, dtypes, chip, sc_on, prefill_par=par_tp8, prefill_topo=topo
    ) == pytest.approx(
        rf.bound_ttft_ms(
            geom, dtypes, chip, sc_off, prefill_par=par_tp8, prefill_topo=topo
        )
    )
    assert rf.envelope_ttft_ms(
        geom, dtypes, chip, sc_on, prefill_par=par_tp8, prefill_topo=topo
    ) == pytest.approx(
        rf.envelope_ttft_ms(
            geom, dtypes, chip, sc_off, prefill_par=par_tp8, prefill_topo=topo
        )
    )
    plan_no = rf.solve_serving_plan(
        geom,
        dtypes,
        chip,
        sc_on,
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    assert any("PREFILL_DRAFT_NO_SPEC" in w for w in plan_no.warnings)
    plan_spec = rf.solve_serving_plan(
        geom,
        dtypes,
        chip,
        replace(sc_on, accept_len=3.0),
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    assert not any("PREFILL_DRAFT_NO_SPEC" in w for w in plan_spec.warnings)

    for dk, hit_rate in itertools.product(("mtp", "dspark"), (0.0, _HALF_HIT)):
        g_k = replace(geom, draft=replace(geom.draft, kind=dk))
        sh_f = rf.StepShape(
            batch=0,
            rows_per_seq=0,
            prefill_tokens=_PREFILL_4K,
            prefix_hit_rate=hit_rate,
            execution="full",
            prefill_draft=True,
        )
        fc_f = next(
            m
            for m in step.step_floor(
                g_k, chip, par_tp8, sh_f, step.FloorOptions(dtypes=dtypes)
            ).modules
            if m.name == "draft_fc"
        )
        fc_c = next(
            m
            for m in step.step_floor(
                g_k,
                chip,
                par_tp8,
                replace(sh_f, execution="ced"),
                step.FloorOptions(dtypes=dtypes),
            ).modules
            if m.name == "draft_fc"
        )
        assert (
            0.0
            < (fc_c.bf16_flops + fc_c.fp8_flops)
            < (fc_f.bf16_flops + fc_f.fp8_flops)
        )


def test_mixed_prefill_draft_and_ced_pp_handoff_and_last_stage() -> None:
    """Verify mixed prefill_draft, CED PP handoff clipping, and last-stage draft."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    geom = replace(
        _base_csa2_geometry(),
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            dense_inter=1024,
            sliding_window=512,
            block_size=4,
        ),
    )
    sc_base = make_scenario(
        "mix-pd", isl=_PREFILL_2K, osl=128, accept_len=2.0, concurrencies=(8,)
    )
    opts = rf.SolveOptions(
        mode="mixed", max_chips=4, topologies=(topo,), compute_crossovers=False
    )
    p_off = rf.solve_serving_plan(
        geom, dtypes, chip, replace(sc_base, prefill_draft=False), opts
    )
    p_on = rf.solve_serving_plan(
        geom, dtypes, chip, replace(sc_base, prefill_draft=True), opts
    )
    assert p_off.recommended is not None
    assert p_on.recommended is not None
    assert p_on.recommended.est_ttft_ms > p_off.recommended.est_ttft_ms

    ced_sh = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="ced"
    )
    par_pp2 = rf.Parallel(tp=2, pp=2)
    pp_opts = rf.FloorOptions(dtypes=dtypes)
    assert (
        scale_pp_stage_floor(
            geom, chip, par_pp2, (ced_sh, pp_opts), (2, 2), reduce="sum"
        ).serial_estimate_s
        < scale_pp_stage_floor(
            geom,
            chip,
            par_pp2,
            (replace(ced_sh, execution="full"), pp_opts),
            (2, 2),
            reduce="sum",
        ).serial_estimate_s
    )
    post_g = stage_slice_geometry(geom, 2, 4)
    assert scale_pp_stage_floor(
        post_g, chip, par_pp2, (ced_sh, pp_opts), (1, 1)
    ).serial_estimate_s == (
        pytest.approx(
            scale_pp_stage_floor(
                post_g,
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
            ).serial_estimate_s
        )
    )

    ced_pref_sh = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=_PREFILL_4K,
        execution="ced",
        prefill_draft=True,
    )
    par_h05 = rf.Parallel(tp=4, pp=2)
    extra_draft = tuple(
        step.prefill_draft_modules(geom, chip, par_h05, ced_pref_sh, pp_opts)
    )
    assert extra_draft
    st_on = eval_balanced_pp_stages(
        geom, chip, par_h05, ced_pref_sh, pp_opts, extra_last_stage=extra_draft
    )
    st_off = eval_balanced_pp_stages(
        geom, chip, par_h05, replace(ced_pref_sh, prefill_draft=False), pp_opts
    )
    assert not any(m.name.startswith("draft") for m in st_on[0][2])
    assert any(m.name.startswith("draft") for m in st_on[1][2])
    assert st_on[0][3] == st_off[0][3]
    assert st_on[1][3].hard_floor_s > st_off[1][3].hard_floor_s
    assert step.step_floor(geom, chip, par_h05, ced_pref_sh, pp_opts) == (
        merge_balanced_pp_stage_floors([s[3] for s in st_on])
    )


def _crossover_ced_test_setup() -> tuple[
    rf.ChipSpec,
    rf.SliceTopology,
    rf.Dtypes,
    DraftSpec,
    rf.ModelGeometry,
    rf.TrafficScenario,
    rf.TrafficScenario,
    rf.TrafficScenario,
    rf.ParetoPoint,
]:
    """Build baseline geometry, scenarios, and target plan for CED crossover tests."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    draft = DraftSpec(
        kind="dspark",
        num_layers=2,
        layer_kind="sliding_attention",
        dense_inter=2048,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=2,
        markov_rank=256,
        draft_kv_dtype="fp8",
        skip_draft_kv_on_offload=True,
        single_row_lm_head_verify=True,
    )
    csa2_geom = replace(_base_csa2_geometry(), draft=draft, sliding_window=1024)
    base_scen = rf.TrafficScenario(
        name="crossover-flags-full",
        isl=_PREFILL_8K,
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
    ced_scen = replace(base_scen, name="crossover-flags-ced", execution="ced")
    do_scen = replace(
        base_scen,
        name="crossover-flags-draft-offload",
        accept_len=2.0,
        prefill_draft=True,
        kv_offload_gb=_OFFLOAD_GB,
    )
    plan = rf.solve_serving_plan(
        csa2_geom,
        dtypes,
        chip,
        base_scen,
        rf.SolveOptions(
            mode="mixed", max_chips=4, topologies=(topo,), compute_crossovers=False
        ),
    )
    assert plan.candidates
    return (
        chip,
        topo,
        dtypes,
        draft,
        csa2_geom,
        base_scen,
        ced_scen,
        do_scen,
        plan.candidates[0],
    )


def test_crossover_propagates_ced_and_offload_flags() -> None:
    """Verify crossover propagates execution, prefill_draft, and draft offload."""
    chip, topo, dtypes, draft, csa2_geom, base_scen, ced_scen, do_scen, target = (
        _crossover_ced_test_setup()
    )
    pools_full, _ = setup_crossover_sweep(
        csa2_geom, dtypes, chip, base_scen, (target,), topologies=(topo,)
    )
    pools_ced, ctx_ced = setup_crossover_sweep(
        csa2_geom, dtypes, chip, ced_scen, (target,), topologies=(topo,)
    )
    pools_do, ctx_do = setup_crossover_sweep(
        csa2_geom, dtypes, chip, do_scen, (target,), topologies=(topo,)
    )
    pools_nospec, _ = setup_crossover_sweep(
        csa2_geom,
        dtypes,
        chip,
        replace(do_scen, accept_len=1.0),
        (target,),
        topologies=(topo,),
    )
    pre_full_s = pools_full.mix_meta[0].bounds.sf_ttft.serial_estimate_s
    assert pools_ced.mix_meta[0].bounds.sf_ttft.serial_estimate_s < pre_full_s
    assert eval_one_mixed_meta(pools_ced.mix_meta[0], 0.5, ctx_ced)[0][3]
    assert pools_do.mix_meta[0].bounds.sf_ttft.serial_estimate_s > pre_full_s
    assert pools_nospec.mix_meta[0].bounds.sf_ttft.serial_estimate_s == pytest.approx(
        pre_full_s
    )
    assert eval_one_mixed_meta(pools_do.mix_meta[0], 0.5, ctx_do)[0][3]

    lin_geom = replace(
        csa2_geom, draft=replace(draft, layer_kind="full_attention", sliding_window=0)
    )
    lin_noskip = replace(
        lin_geom, draft=replace(lin_geom.draft, skip_draft_kv_on_offload=False)
    )
    lin_target = replace(
        target, decode_pool=replace(target.decode_pool, kv_offload_gb=_OFFLOAD_GB)
    )
    lin_scen = replace(do_scen, kv_offload_gb=_OFFLOAD_GB)
    pools_off, _ = setup_crossover_sweep(
        lin_geom, dtypes, chip, lin_scen, (lin_target,), topologies=(topo,)
    )
    pools_ns, _ = setup_crossover_sweep(
        lin_noskip, dtypes, chip, lin_scen, (lin_target,), topologies=(topo,)
    )
    lkp_off = _KvPartsLookup(
        lin_geom,
        dtypes,
        chip,
        _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True),
    )
    lkp_ns = _KvPartsLookup(
        lin_noskip,
        dtypes,
        chip,
        _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True),
    )
    kv_off = _build_mixed_kv_geometry(pools_off.mix_meta[0].point, lin_scen, lkp_off)
    kv_ns = _build_mixed_kv_geometry(pools_ns.mix_meta[0].point, lin_scen, lkp_ns)
    ctx_len = max(1, lin_scen.isl + lin_scen.osl)
    slope_off, _ = pcie_offload_slopes(
        *lkp_off.offload_kv_parts(pools_off.mix_meta[0].point.decode_pool, ctx_len),
        chip,
    )
    slope_ns, _ = pcie_offload_slopes(
        *lkp_ns.offload_kv_parts(pools_ns.mix_meta[0].point.decode_pool, ctx_len), chip
    )
    assert slope_off < slope_ns
    assert kv_off.cap_ratio >= kv_ns.cap_ratio
    assert pools_off.mix_meta[0].d_pool.kv_offload_gb == pytest.approx(_OFFLOAD_GB)


def test_cli_and_emit_ced_execution_prefill_draft_provenance_and_fail_closed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --execution ced and --prefill-draft fail-closed checks and provenance."""
    cfg_path = FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    qwen_geom = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    qwen_no_mtp = replace(qwen_geom, draft=None, mtp_layers=0)
    parser = cli.build_parser()
    mtp_args = parser.parse_args(
        ["solve", "--config", str(cfg_path), "--prefill-draft"]
    )
    assert cli.validate_cli_geometry_flags(mtp_args, qwen_geom) == qwen_geom

    for flag, val, match_txt, tgt_geom, extra in (
        ("--execution", "ced", "CED", qwen_geom, ()),
        (
            "--prefill-draft",
            None,
            "draft",
            qwen_no_mtp,
            ("--hf-overrides", '{"text_config": {"mtp_num_hidden_layers": 0}}'),
        ),
    ):
        args_list = [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "8",
            *extra,
            flag,
        ]
        if val is not None:
            args_list.append(val)
        parsed = parser.parse_args(args_list)
        with pytest.raises(ValueError, match=match_txt):
            cli.validate_cli_geometry_flags(parsed, tgt_geom)
        assert cli.main(args_list) == cli.EXIT_ERROR
        assert match_txt in capsys.readouterr().err

    ced_host_geom = replace(
        _base_csa2_geometry(),
        host_tables=(
            HostTableSpec(name="tbl", layer_ids=(0,), elem_count=_HOST_TABLE_L0_ELEMS),
        ),
        draft=DraftSpec(kind="dspark", num_layers=1, layer_kind="full_attention"),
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
        rf.SolveOptions(
            mode="mixed",
            max_chips=4,
            draft_config_source="/x/d.json",
            compute_crossovers=False,
        ),
    )
    ced_payload = emit.build_solve_payload(
        ced_plan, chip=rf.CHIPS["tpu7x"], dtypes=rf.Dtypes(), model="synthetic_ced"
    )
    supplied = {e["flag"]: e for e in ced_payload["provenance"]["supplied_values"]}
    assert supplied["--execution"]["value"] == "ced"
    assert supplied["--host-table-residency"]["value"] == "first"
    assert supplied["--prefill-draft"]["value"] is True
    assert supplied["--draft-config"]["value"] == "/x/d.json"
    assert json.loads(json.dumps(ced_payload))["provenance"]["supplied_values"]


def test_ced_pp_unpadded_clamps_hbm_across_stage_switch() -> None:
    """Verify unpadded CED PP clamps per-stage buckets by full execution on switch."""
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    hbm_bytes_per_tok = 1_000_000.0
    moe_inter_big = 8192
    dense_inter_small = 128
    experts_eight = 8
    prefill_16k = 16_384
    geom = replace(
        base,
        num_experts=experts_eight,
        top_k=experts_eight,
        moe_inter=moe_inter_big,
        dense_inter=dense_inter_small,
        ffn_kinds=("dense", "dense", "moe", "moe"),
        n_moe_layers=2,
        n_dense_layers=2,
        sparse_attn=replace(
            base.sparse_attn,
            kv_source_layer_ids=(0, 3),
            index_source_layer_ids=(0, 3),
        ),
        host_tables=(
            HostTableSpec(
                name="hbm_l0",
                layer_ids=(0,),
                elem_count=_HOST_TABLE_L0_ELEMS,
                default_hbm_resident=True,
                shard_axis="tp",
                h2d_bytes_per_tok=hbm_bytes_per_tok,
                dense_proj_params=0,
            ),
        ),
    )
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    par = rf.Parallel(tp=2, pp=2, moe="ep", ep=2)
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    opts = UnpaddedFloorOptions(dtypes=dt, topology=topo, zero_weights=False)
    sh_ced = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=prefill_16k, execution="ced"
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


_ARGPARSE_EXIT_CODE = 2
_CLAMPED_DRAFT_TP = 4
_UNEVEN_PART = (1, 3)
_BALANCED_PART = (2, 2)
_STAGE_VOCAB = 250_000
_STAGE_PREFILL = 512
_HC_MULT = 4
_HC_LOWRANK = 320
_HANDOFF_SW = 129
_HANDOFF_PREFILL = 500
_HANDOFF_PCP = 4
_SHORT_PREFILL = 64


def test_explain_rejects_execution_and_prefill_draft_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify explain rejects --execution and --prefill-draft and works without them."""
    parser = cli.build_parser()
    cfg_path = FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    for flag_args, flag_name in (
        (["--execution", "ced"], "--execution"),
        (["--execution", "full"], "--execution"),
        (["--prefill-draft"], "--prefill-draft"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(
                ["explain", "--config", str(cfg_path), "--tp", "4", *flag_args]
            )
        assert exc_info.value.code == _ARGPARSE_EXIT_CODE
        assert flag_name in capsys.readouterr().err

    rc = cli.main(["explain", "--config", str(cfg_path), "--tp", "8", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)


def _prefill_rate_from_buckets(
    buckets: tuple[float, float, float, LinkCutLoad, float],
    chip: rf.ChipSpec,
    topo: rf.SliceTopology,
) -> float:
    """Convert unpadded prefill resource buckets into a DP=1 request rate ceiling."""
    hbm_s, mm_s, vec_s, link_load, pcie_s = buckets
    coll_s = eval_link_subset_bound_s(link_load, chip, topo)
    return 1.0 / max(hbm_s, mm_s, vec_s, coll_s, pcie_s)


def test_prefill_capacity_ceiling_respects_uneven_pp_partition() -> None:
    """Verify CED + PP prefill ceiling handles (1, 3), (2, 2), and None partitions."""
    geom = replace(_base_csa2_geometry(), sliding_window=_RED_CSA2_SW)
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    par_pp2 = rf.Parallel(tp=4, pp=2)
    scen = replace(
        make_scenario("ced-uneven", isl=_PREFILL_8K, osl=1, concurrencies=(1,)),
        execution="ced",
    )
    ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    bound_in = _context_to_bound_input(ctx, topo, par_pp2)

    rates: dict[tuple[int, ...] | None, float] = {}
    for part in (_BALANCED_PART, _UNEVEN_PART, None):
        buckets = _eval_unpadded_prefill_buckets_with_pcie(
            bound_in, par_pp2, topo, zero_weights=True, pp_part=part
        )
        rates[part] = _prefill_rate_from_buckets(buckets, chip, topo)
    assert rates[_BALANCED_PART] < rates[_UNEVEN_PART] < rates[None]

    pre_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_8K, execution="ced"
    )
    for part in (_BALANCED_PART, _UNEVEN_PART):
        fl = scale_pp_stage_floor(
            geom,
            chip,
            par_pp2,
            (pre_shape, rf.FloorOptions(dtypes=dtypes, topology=topo)),
            part,
        )
        achieved = 1.0 / fl.serial_estimate_s
        assert achieved <= rates[part] * (1.0 + _BOUND_REL_TOL)
        assert achieved <= rates[None] * (1.0 + _BOUND_REL_TOL)

    pref_22 = _build_prefill_option(ctx, topo, par_pp2, pp_part=_BALANCED_PART)
    pref_13 = _build_prefill_option(ctx, topo, par_pp2, pp_part=_UNEVEN_PART)
    assert pref_22 is not None
    assert pref_13 is not None
    assert _prefill_unit_capacity_rate(ctx, pref_22) == pytest.approx(
        rates[_BALANCED_PART]
    )
    assert _prefill_unit_capacity_rate(ctx, pref_13) == pytest.approx(
        rates[_UNEVEN_PART]
    )
    assert _prefill_unit_capacity_rate(
        ctx, replace(pref_22, pp_stage_partition=None, pp_part=None)
    ) == pytest.approx(rates[None])
    assert _mixed_capacity_work_bound(bound_in, 1, pp_part=_UNEVEN_PART) > (
        _mixed_capacity_work_bound(bound_in, 1, pp_part=_BALANCED_PART)
    )
    assert _disagg_capacity_work_bound(
        bound_in, par_pp2, topo, (1, 1, 1), _UNEVEN_PART
    ) > _disagg_capacity_work_bound(bound_in, par_pp2, topo, (1, 1, 1), _BALANCED_PART)
    assert rf.pool_capacity_bound(
        geom,
        dtypes,
        chip,
        scen,
        decode_par=par_pp2,
        decode_topo=topo,
        pp_part=_UNEVEN_PART,
    ) > rf.pool_capacity_bound(
        geom,
        dtypes,
        chip,
        scen,
        decode_par=par_pp2,
        decode_topo=topo,
        pp_part=_BALANCED_PART,
    )
    for bad_part in ((1, 1), (0, 4)):
        with pytest.raises(ValueError, match="Invalid pp_part"):
            _eval_unpadded_prefill_buckets_with_pcie(
                bound_in, par_pp2, topo, zero_weights=True, pp_part=bad_part
            )

    assert geom.sparse_attn is not None
    b3_geom = replace(geom, sparse_attn=replace(geom.sparse_attn, ced_boundary=3))
    b3_part = (3, 1)
    for zero_w in (True, False):
        ced_scen = replace(
            make_scenario("ced-clamp", isl=512, osl=1, concurrencies=(1,)),
            execution="ced",
        )
        full_scen = replace(ced_scen, execution="full")
        ced_in = _context_to_bound_input(
            _solve_ctx_for_test(b3_geom, dtypes, chip, ced_scen), topo, par_pp2
        )
        full_in = _context_to_bound_input(
            _solve_ctx_for_test(b3_geom, dtypes, chip, full_scen), topo, par_pp2
        )
        ced_b = _eval_unpadded_prefill_buckets_with_pcie(
            ced_in, par_pp2, topo, zero_weights=zero_w, pp_part=b3_part
        )
        full_b = _eval_unpadded_prefill_buckets_with_pcie(
            full_in, par_pp2, topo, zero_weights=zero_w, pp_part=b3_part
        )
        c_hbm, c_mm, c_vec, _c_ici, c_pcie = ced_b
        f_hbm, f_mm, f_vec, _f_ici, f_pcie = full_b
        for ced_v, full_v in (
            (c_hbm, f_hbm),
            (c_mm, f_mm),
            (c_vec, f_vec),
            (c_pcie, f_pcie),
        ):
            assert ced_v <= full_v * (1.0 + _BOUND_REL_TOL)


def test_scenario_overrides_carry_execution_and_prefill_draft() -> None:
    """Verify build_example_scenario forwards execution and prefill_draft overrides."""
    default_scen = rf.build_example_scenario("chat-8k1k")
    assert default_scen.execution == "full"
    assert default_scen.prefill_draft is False
    ced_scen = rf.build_example_scenario(
        "chat-8k1k",
        overrides=rf.ScenarioOverrides(execution="ced", prefill_draft=True),
    )
    assert ced_scen.execution == "ced"
    assert ced_scen.prefill_draft is True


def test_ced_stage_selection_matches_step_ranker() -> None:
    """Verify direct pass_costs rejects PP>1 active CED and step floors agree."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=4, pp=2)
    shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_STAGE_PREFILL, execution="ced"
    )
    opts = rf.FloorOptions(dtypes=dtypes)
    geoms = (
        replace(_base_csa2_geometry(), vocab=_STAGE_VOCAB, sliding_window=_RED_CSA2_SW),
        replace(
            _base_csa2_geometry(),
            sliding_window=_RED_CSA2_SW,
            hc_mult=_HC_MULT,
            hc_lowrank=_HC_LOWRANK,
        ),
    )
    for geom in geoms:
        with pytest.raises(ValueError, match="step_floor"):
            rf.pass_costs(geom, par, shape, dtypes, chip=chip)
        stages = eval_balanced_pp_stages(geom, chip, par, shape, opts)
        best = max(stages, key=lambda item: rank_ced_stage(item[2], chip, None, par))
        sf_step = step.step_floor(geom, chip, par, shape, opts)
        sf_part = scale_pp_stage_floor(geom, chip, par, (shape, opts), _BALANCED_PART)
        assert sf_step == merge_balanced_pp_stage_floors([item[3] for item in stages])
        assert sf_step.hard_floor_s == pytest.approx(best[3].hard_floor_s)
        assert sf_step.hard_floor_s == pytest.approx(sf_part.hard_floor_s, rel=_RED_TOL)
        assert sf_step.serial_estimate_s == pytest.approx(
            sf_part.serial_estimate_s, rel=_RED_TOL
        )


def test_ced_pp_stage_embed_and_head_ownership() -> None:
    """Verify PP>1 CED assigns embed, lm_head, and HC mixer to end stages only."""
    geom = replace(
        _base_csa2_geometry(),
        sliding_window=_RED_CSA2_SW,
        hc_mult=_HC_MULT,
        hc_lowrank=_HC_LOWRANK,
    )
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=4, pp=2)
    par1 = rf.Parallel(tp=4, pp=1)
    shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_STAGE_PREFILL, execution="ced"
    )
    with pytest.raises(ValueError, match="step_floor"):
        rf.pass_costs(geom, par, shape, dtypes, chip=chip)
    stages = eval_balanced_pp_stages(
        geom, chip, par, shape, rf.FloorOptions(dtypes=dtypes)
    )
    s0_mods = {m.name: m for m in stages[0][2]}
    s1_mods = {m.name: m for m in stages[1][2]}
    assert "embed" in s0_mods
    assert "lm_head" not in s0_mods
    assert "lm_head" in s1_mods
    assert "embed" not in s1_mods
    s0_geom = stage_slice_geometry(geom, 0, 2)
    hc_no_head = next(
        m
        for m in rf.pass_costs(
            s0_geom,
            par1,
            shape,
            dtypes,
            chip=chip,
            include_embed=True,
            include_lm_head=False,
        )
        if m.name == "hc_proj"
    )
    hc_with_head = next(
        m
        for m in rf.pass_costs(
            s0_geom,
            par1,
            shape,
            dtypes,
            chip=chip,
            include_embed=True,
            include_lm_head=True,
        )
        if m.name == "hc_proj"
    )
    assert s0_mods["hc_proj"].hbm_bytes == pytest.approx(hc_no_head.hbm_bytes)
    assert s0_mods["hc_proj"].hbm_bytes < hc_with_head.hbm_bytes


def test_execution_ced_requires_sliding_window() -> None:
    """Verify CLI flag validation rejects --execution ced when sliding_window <= 0."""
    cfg_path = FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    parsed = cli.build_parser().parse_args(
        ["solve", "--config", str(cfg_path), "--execution", "ced"]
    )
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    assert cli.validate_cli_geometry_flags(parsed, base) == base
    for bad_geom in (
        replace(base, sliding_window=0),
        replace(
            base,
            sliding_window=0,
            sparse_attn=replace(base.sparse_attn, ced_boundary=0, ced_post_only=True),
        ),
    ):
        with pytest.raises(ValueError, match="sliding_window"):
            cli.validate_cli_geometry_flags(parsed, bad_geom)


def test_pp_handoff_helper_parity_padded_and_unpadded() -> None:
    """Verify single shared handoff helpers match padded and unpadded P2P sizing."""
    assert partition._pp_handoff_mods is modules._pp_handoff_mods
    assert partition._stage_handoff_shape is modules._stage_handoff_shape
    assert step._pp_handoff_mods is modules._pp_handoff_mods
    assert step._stage_handoff_shape is modules._stage_handoff_shape
    geom = replace(_base_csa2_geometry(), sliding_window=_HANDOFF_SW, hc_mult=_HC_MULT)
    stage_end = slice_geometry_layers(geom, 0, 2)
    stage_pre = slice_geometry_layers(geom, 0, 1)
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=2, pp=2, pcp=_HANDOFF_PCP)
    shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_HANDOFF_PREFILL, execution="ced"
    )
    assert (
        modules._pp_handoff_mods(stage_end, chip, rf.Parallel(tp=2, pp=1), shape) == []
    )
    assert modules._stage_handoff_shape(stage_pre, shape) == shape

    expected_replay = _ced_replay_shape(stage_end, shape, unpadded_linear=False)
    assert modules._stage_handoff_shape(stage_end, shape) == expected_replay
    raw_uncached = float(_HANDOFF_SW) / float(_HANDOFF_PCP)
    bytes_per_row = float(geom.hidden * _HC_MULT) * ACTIVATION_BYTES_BF16
    padded_mod = modules._pp_handoff_mods(stage_end, chip, par, expected_replay)[0]
    unpad_shape = modules._stage_handoff_shape(stage_end, shape, unpadded_linear=True)
    unpad_mod = modules._pp_handoff_mods(
        stage_end, chip, par, unpad_shape, unpadded_linear=True
    )[0]
    assert padded_mod.collectives[0].payload == pytest.approx(
        float(math.ceil(raw_uncached)) * bytes_per_row
    )
    assert unpad_mod.collectives[0].payload == pytest.approx(
        raw_uncached * bytes_per_row
    )
    assert unpad_mod.collectives[0].payload < padded_mod.collectives[0].payload
    assert (
        padded_mod
        == modules._pp_handoff_mods(
            stage_end,
            chip,
            replace(par, ranks_per_chip=chip.cores_per_chip),
            expected_replay,
        )[0]
    )


def test_ced_active_predicate_grid() -> None:
    """Verify _is_ced_active and _stage_uses_ced_handoff across the mode grid."""
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    ced_long = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_STAGE_PREFILL, execution="ced"
    )
    cases = (
        (base, ced_long, True),
        (
            replace(
                base,
                sparse_attn=replace(
                    base.sparse_attn, ced_boundary=0, ced_post_only=True
                ),
            ),
            ced_long,
            True,
        ),
        (
            replace(
                base,
                sparse_attn=replace(
                    base.sparse_attn, ced_boundary=0, ced_post_only=False
                ),
            ),
            ced_long,
            False,
        ),
        (
            replace(
                base,
                sparse_attn=replace(
                    base.sparse_attn, ced_boundary=base.num_layers, ced_post_only=False
                ),
            ),
            ced_long,
            False,
        ),
        (replace(base, sliding_window=0), ced_long, False),
        (replace(base, sparse_attn=None), ced_long, False),
        (base, replace(ced_long, prefill_tokens=_RED_CSA2_SW), False),
        (base, replace(ced_long, prefill_tokens=_SHORT_PREFILL), False),
        (base, replace(ced_long, prefill_tokens=0), False),
        (base, replace(ced_long, execution="full"), False),
    )
    for geom_case, shape_case, expected in cases:
        assert modules._is_ced_active(geom_case, shape_case) is expected

    assert (
        modules._stage_uses_ced_handoff(slice_geometry_layers(base, 0, 1), ced_long)
        is False
    )
    assert (
        modules._stage_uses_ced_handoff(slice_geometry_layers(base, 0, 2), ced_long)
        is True
    )
    assert (
        modules._stage_uses_ced_handoff(slice_geometry_layers(base, 0, 3), ced_long)
        is True
    )
    assert (
        modules._stage_uses_ced_handoff(slice_geometry_layers(base, 2, 4), ced_long)
        is True
    )
    assert (
        modules._stage_uses_ced_handoff(base, replace(ced_long, execution="full"))
        is False
    )
    assert (
        modules._stage_uses_ced_handoff(replace(base, sliding_window=0), ced_long)
        is False
    )


def test_ced_inactive_without_boundary_matches_full() -> None:
    """Verify non-CED sparse models with execution='ced' match execution='full'."""
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    no_boundary = replace(
        base,
        sliding_window=_RED_CSA2_SW,
        sparse_attn=replace(base.sparse_attn, ced_boundary=0, ced_post_only=False),
    )
    msa_sw = replace(_base_msa_geometry(), sliding_window=_RED_CSA2_SW)
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    opts = rf.FloorOptions(dtypes=dtypes)
    ced_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_PREFILL_4K, execution="ced"
    )
    full_shape = replace(ced_shape, execution="full")
    for geom, pp in itertools.product((no_boundary, msa_sw), (1, 2)):
        par = rf.Parallel(tp=4, pp=pp)
        assert rf.pass_costs(geom, par, ced_shape, dtypes, chip=chip) == rf.pass_costs(
            geom, par, full_shape, dtypes, chip=chip
        )
        assert step.step_floor(geom, chip, par, ced_shape, opts) == step.step_floor(
            geom, chip, par, full_shape, opts
        )
        if pp > 1:
            assert scale_pp_stage_floor(
                geom, chip, par, (ced_shape, opts), _BALANCED_PART
            ) == scale_pp_stage_floor(
                geom, chip, par, (full_shape, opts), _BALANCED_PART
            )


def test_prefill_draft_clamps_draft_tp_below_target_tp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prefill-draft passes clamped draft_parallel when draft heads < TP."""
    geom = replace(
        _base_csa2_geometry(),
        num_heads=16,
        draft=DraftSpec(
            kind="dspark",
            num_layers=1,
            layer_kind="full_attention",
            num_heads=_CLAMPED_DRAFT_TP,
            num_kv_heads=_CLAMPED_DRAFT_TP,
            head_dim=_RED_CSA2_SW,
        ),
    )
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    chip = rf.CHIPS["tpu7x"]
    shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=_SHORT_PREFILL, prefill_draft=True
    )
    seen_tps: list[int] = []
    orig_fc = step._draft_fc_module

    def _recording_fc(
        target_geom: rf.ModelGeometry,
        parallel: rf.Parallel,
        batch_and_spec_k: tuple[float, int],
        target_dtypes: rf.Dtypes,
        *,
        chip: rf.ChipSpec,
    ) -> modules.ModuleCost:
        """Record parallel.tp supplied to _draft_fc_module before delegating."""
        seen_tps.append(parallel.tp)
        return orig_fc(
            target_geom, parallel, batch_and_spec_k, target_dtypes, chip=chip
        )

    monkeypatch.setattr(step, "_draft_fc_module", _recording_fc)
    par_wide = rf.Parallel(tp=_PCP_EIGHT)
    par_clamped = rf.Parallel(tp=_CLAMPED_DRAFT_TP)
    mods_wide = step.prefill_draft_modules(
        geom, chip, par_wide, shape, rf.FloorOptions(dtypes=dtypes)
    )
    assert seen_tps == [_CLAMPED_DRAFT_TP]
    mods_clamped = step.prefill_draft_modules(
        geom, chip, par_clamped, shape, rf.FloorOptions(dtypes=dtypes)
    )
    assert mods_wide == mods_clamped
    seen_tps.clear()
    _eval_unpadded_modules(
        geom,
        chip,
        par_wide,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True),
    )
    assert seen_tps == [_CLAMPED_DRAFT_TP, _CLAMPED_DRAFT_TP]
