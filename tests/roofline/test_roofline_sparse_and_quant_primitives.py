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
"""Unit tests for sparse attention (MSA/QSA/CSA2), 4-bit KV, and dual-HC primitives."""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from typing import Any

import pytest

from tests.roofline.conftest import (
    assert_pp_stage_weight_conservation,
    load_locked_config,
    modules_by_name,
)
from vllm_torchtpu import roofline as rf
from vllm_torchtpu.roofline import geometry as geometry_mod
from vllm_torchtpu.roofline import hf_loader, memory, modules, partition, solver, step
from vllm_torchtpu.roofline.constants import (
    ACTIVATION_BYTES_BF16,
    BF16_BYTES,
    FP4_BYTES,
    FP8_BLOCK_SCALE_BYTES,
    FP8_BYTES,
    FP8_UE8M0_32X32_BYTES,
    FP32_BYTES,
    INT4_INDEX_SCALE_BYTES,
    INT8_BYTES,
    MATMUL_FLOP_PER_MAC,
    MXFP4_BYTES,
    MXFP8_BYTES,
    NVFP4_BYTES,
    QSA_RAW_RING_TILE_ROWS,
    SPARSE_MLA_SCALE_BYTES,
    ModelSpec,
)
from vllm_torchtpu.roofline.geometry import (
    balanced_pp_stage_ranges,
    slice_geometry_layers,
)
from vllm_torchtpu.roofline.modules import (
    csa2_layer_weight_elems,
    kv_bytes_per_token_per_layer,
    sparse_gqa_index_layer_weight_elems,
)

_UNIT_BYTE_TOL = 1e-6
_FP8_UE8M0_32X32_EXPECTED = FP8_BYTES + FP8_BYTES / (32.0 * 32.0)
_INT4_PTH_SCALE_BYTES_PER_HEAD = 2.0 * FP32_BYTES
_CSA2_INDEX_BYTES = 128.0 * FP8_BYTES + FP32_BYTES
_CSA2_COMPRESS_RATIO = 0.25
_QSA_COMP_K_BYTES = 128.0 * BF16_BYTES / 64.0
_QSA_FIXED_STATE_BYTES = float(QSA_RAW_RING_TILE_ROWS * 1 * 128) * BF16_BYTES
_CSA2_HIDDEN = 6144
_CSA2_HEAD_DIM = 512
_CSA2_ROPE_DIM = 64
_CSA2_INDEX_TOPK = 2048
_CSA2_INDEX_HD = 128
_CSA2_O_LORA = 256
_CSA2_O_GROUPS = 2


def _base_msa_geometry() -> rf.ModelGeometry:
    """Build a 4-layer MSA sparse-GQA geometry matching tier-1 parameters."""
    return rf.ModelGeometry(
        hidden=4096,
        num_layers=4,
        layer_types=("sparse_gqa",) * 4,
        num_heads=32,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=16,
        top_k=4,
        moe_inter=1024,
        shared_inter=1024,
        dense_inter=4096,
        vocab=32000,
        mtp_layers=0,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=2048,
        ffn_kinds=("moe",) * 4,
        n_moe_layers=4,
        n_dense_layers=0,
        sparse_attn=rf.SparseAttnSpec(
            kind="msa",
            kv_source_layer_ids=(0, 1, 2, 3),
            index_source_layer_ids=(0, 1, 2, 3),
            sparse_block_size=64,
            sparse_topk_blocks=64,
            sparse_local_block=0,
            dcp_span="tp",
            index_cache_sharded=False,
        ),
    )


def _base_csa2_geometry() -> rf.ModelGeometry:
    """Build a 4-layer CSA2 packed-MLA geometry with SWA trunk and O-LoRA."""
    return rf.ModelGeometry(
        hidden=_CSA2_HIDDEN,
        num_layers=4,
        layer_types=("csa2",) * 4,
        num_heads=64,
        num_kv_heads=1,
        head_dim=_CSA2_HEAD_DIM,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=32,
        top_k=4,
        moe_inter=1024,
        shared_inter=1024,
        dense_inter=4096,
        vocab=32000,
        mtp_layers=1,
        q_lora_rank=1536,
        kv_lora_rank=0,
        qk_nope_head_dim=0,
        qk_rope_head_dim=_CSA2_ROPE_DIM,
        v_head_dim=128,
        index_n_heads=32,
        index_head_dim=_CSA2_INDEX_HD,
        index_topk=_CSA2_INDEX_TOPK,
        sliding_window=128,
        compress_ratios=(0.0, 0.0, 0.0, 0.0),
        ffn_kinds=("moe",) * 4,
        n_moe_layers=4,
        n_dense_layers=0,
        sparse_attn=rf.SparseAttnSpec(
            kind="csa2",
            kv_source_layer_ids=(0, 2),
            index_source_layer_ids=(1, 2, 3),
            candidate_scan_cap=4096,
            index_record_bytes=_CSA2_INDEX_BYTES,
            ced_boundary=2,
            swa_bytes_per_tok=float(_CSA2_HEAD_DIM) * BF16_BYTES,
            o_lora_rank=_CSA2_O_LORA,
            o_groups=_CSA2_O_GROUPS,
        ),
    )


def _base_qsa_geometry() -> rf.ModelGeometry:
    """Build a 4-layer QSA indexed GQA geometry with compressed indexer keys."""
    return rf.ModelGeometry(
        hidden=2048,
        num_layers=4,
        layer_types=("indexed_attention",) * 4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=16,
        top_k=4,
        moe_inter=1024,
        shared_inter=1024,
        dense_inter=4096,
        vocab=32000,
        mtp_layers=0,
        index_n_heads=8,
        index_head_dim=128,
        qsa_budget=2048,
        ffn_kinds=("moe",) * 4,
        n_moe_layers=4,
        n_dense_layers=0,
        sparse_attn=rf.SparseAttnSpec(
            kind="qsa",
            kv_source_layer_ids=(0, 1, 2, 3),
            index_source_layer_ids=(0, 1, 2, 3),
            compressed_key_bytes_per_tok=_QSA_COMP_K_BYTES,
            sparse_block_size=64,
            sparse_topk_blocks=32,
            dcp_span="kv_head_group",
            fixed_state_page_bytes=_QSA_FIXED_STATE_BYTES,
            indexer_kv_heads=1,
        ),
    )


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


def _csa2_40_geometry(*, ced_post_only: bool = False) -> rf.ModelGeometry:
    """Build a 40-layer CSA2 geometry with sparse KV/index sources and SWA trunk."""
    return replace(
        _base_csa2_geometry(),
        num_layers=40,
        layer_types=("csa2",) * 40,
        mtp_layers=0,
        ffn_kinds=("moe",) * 40,
        n_moe_layers=40,
        n_dense_layers=0,
        sliding_window=128,
        compress_ratios=(0.0,) * 40,
        sparse_attn=rf.SparseAttnSpec(
            kind="csa2",
            kv_source_layer_ids=(0, 5, 10, 15, 20, 25, 30, 35),
            index_source_layer_ids=tuple(range(10, 40)),
            candidate_scan_cap=4096,
            index_record_bytes=_CSA2_INDEX_BYTES,
            ced_boundary=0 if ced_post_only else 10,
            ced_post_only=ced_post_only,
            swa_bytes_per_tok=float(_CSA2_HEAD_DIM) * BF16_BYTES,
            o_lora_rank=_CSA2_O_LORA,
            o_groups=_CSA2_O_GROUPS,
        ),
    )


def _min_kv_bytes(
    geom: rf.ModelGeometry,
    par: rf.Parallel,
    shape: rf.StepShape,
    dtypes: rf.Dtypes,
    mod_name: str,
) -> float:
    """Return strict HBM bytes read beyond weight baseline for one module."""
    chip = rf.CHIPS["tpu7x"]
    z_shape = replace(shape, batch=0, rows_per_seq=0, context=0, prefill_tokens=0)
    full = next(
        m
        for m in rf.pass_costs(geom, par, shape, dtypes, chip=chip)
        if m.name == mod_name
    )
    zero = next(
        m
        for m in rf.pass_costs(geom, par, z_shape, dtypes, chip=chip)
        if m.name == mod_name
    )
    return full.strict_hbm_bytes - zero.strict_hbm_bytes


def test_sparse_attn_indexer_and_int4_kv_bytes() -> None:
    """Verify MSA, QSA, and CSA2 KV sizing, score caps, and 4-bit per-head KV."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(
        w_dense=FP8_BYTES,
        w_expert=MXFP4_BYTES,
        kv=FP8_BYTES,
        kv_dtype="fp8",
    )
    int4_dtypes = rf.Dtypes(
        w_dense=FP8_BYTES,
        w_expert=MXFP4_BYTES,
        kv=FP4_BYTES,
        kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE,
    )

    msa = _base_msa_geometry()
    par_tp8 = rf.Parallel(tp=8, pp=1, moe="ep", ep=8)
    expected_msa_fp8 = float(2 * 1 * 128) * FP8_BYTES + float(128) * FP8_BYTES
    assert kv_bytes_per_token_per_layer(
        msa, fp8_dtypes, par_tp8, "gqa", physical=False, chip=chip
    ) == pytest.approx(expected_msa_fp8)

    expected_msa_i4 = (
        float(2 * 128 * 1) * FP4_BYTES
        + _INT4_PTH_SCALE_BYTES_PER_HEAD
        + float(128) * FP4_BYTES
        + INT4_INDEX_SCALE_BYTES
    )
    assert kv_bytes_per_token_per_layer(
        msa, int4_dtypes, par_tp8, "gqa", physical=True, chip=chip
    ) == pytest.approx(expected_msa_i4)

    par_dcp4 = rf.Parallel(tp=8, pp=1, moe="ep", ep=8, kv_split=4)
    expected_dcp4_heads = 2
    assert modules.kv_heads_on_rank(msa, par_dcp4) == expected_dcp4_heads

    msa_dense = replace(msa, sparse_attn=None, layer_types=("full_attention",) * 4)
    floor_msa = rf.step_floor(
        msa,
        chip,
        par_tp8,
        rf.StepShape(batch=4, context=32768),
        rf.FloorOptions(dtypes=fp8_dtypes),
    )
    floor_dense = rf.step_floor(
        msa_dense,
        chip,
        par_tp8,
        rf.StepShape(batch=4, context=32768),
        rf.FloorOptions(dtypes=fp8_dtypes),
    )
    gqa_msa = next(mod for mod in floor_msa.modules if mod.name == "gqa")
    gqa_dense = next(mod for mod in floor_dense.modules if mod.name == "gqa")
    assert gqa_msa.bf16_flops < gqa_dense.bf16_flops
    assert gqa_msa.fp8_flops > gqa_dense.fp8_flops

    qsa = _base_qsa_geometry()
    par_qsa = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    bd_qsa = rf.hbm_breakdown_per_core_bytes(
        qsa, fp8_dtypes, par_qsa, rf.SeqKvLayout(4, 32768), chip=chip
    )
    assert bd_qsa.state == pytest.approx(4 * 4 * _QSA_FIXED_STATE_BYTES)

    csa2 = _base_csa2_geometry()
    par_csa = rf.Parallel(tp=4, pp=1, moe="ep", ep=4)
    bd_csa = rf.hbm_breakdown_per_core_bytes(
        csa2,
        fp8_dtypes,
        par_csa,
        rf.SeqKvLayout(2, 4096, physical_kv_layout=True),
        chip=chip,
    )
    packed_nope = _CSA2_HEAD_DIM - _CSA2_ROPE_DIM
    latent_fp8_phys = (
        float(
            math.ceil(
                (float(packed_nope) * FP8_BYTES + float(_CSA2_ROPE_DIM) * BF16_BYTES)
                / 128.0
            )
        )
        * 128.0
    )
    expected_csa_kv = float(2) * (
        float(4096) * (2.0 * latent_fp8_phys + 3.0 * _CSA2_INDEX_BYTES)
        + 4.0 * float(128) * (float(_CSA2_HEAD_DIM) * BF16_BYTES)
    )
    assert bd_csa.kv == pytest.approx(expected_csa_kv)

    bd_csa_i4 = rf.hbm_breakdown_per_core_bytes(
        csa2,
        int4_dtypes,
        par_csa,
        rf.SeqKvLayout(2, 4096, physical_kv_layout=False),
        chip=chip,
    )
    expected_i4_latent = (
        float(packed_nope) * FP4_BYTES + float(_CSA2_ROPE_DIM) * BF16_BYTES + FP32_BYTES
    )
    expected_csa_i4_kv = float(2) * (
        float(4096) * (2.0 * expected_i4_latent + 3.0 * _CSA2_INDEX_BYTES)
        + 4.0 * float(128) * (float(_CSA2_HEAD_DIM) * BF16_BYTES)
    )
    assert bd_csa_i4.kv == pytest.approx(expected_csa_i4_kv)


def test_csa2_o_lora_param_and_tp4_hbm_conservation() -> None:
    """Verify CSA2 O-LoRA element counts, param_counts, and TP=4 + PP=2 conservation."""
    chip = rf.CHIPS["tpu7x"]
    csa2 = replace(_base_csa2_geometry(), q_lora_rank=1536)
    tp = 4
    heads_per_rank = 64 // tp
    expected_q = float(_CSA2_HIDDEN * 1536 + 1536 * heads_per_rank * _CSA2_HEAD_DIM)
    expected_kv_k = float(_CSA2_HIDDEN * _CSA2_HEAD_DIM)
    expected_o = float(heads_per_rank * csa2.v_head_dim * _CSA2_O_LORA) + float(
        _CSA2_O_GROUPS * _CSA2_O_LORA * _CSA2_HIDDEN
    ) / float(tp)
    assert csa2_layer_weight_elems(csa2, tp) == pytest.approx(
        expected_q + expected_kv_k + expected_o
    )

    unsharded_layer = csa2_layer_weight_elems(csa2, 1)
    indexer_elems = float(3) * modules.dsa_indexer_layer_weight_elems(csa2)
    params = rf.param_counts(csa2)
    assert params.attention == pytest.approx(4.0 * unsharded_layer + indexer_elems)

    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par_tp4_pp2 = rf.Parallel(tp=4, pp=2, moe="ep", ep=4)
    stages = [slice_geometry_layers(csa2, 0, 2), slice_geometry_layers(csa2, 2, 4)]
    assert_pp_stage_weight_conservation(
        csa2,
        stages,
        dtypes,
        par_tp4_pp2,
        rf.SeqKvLayout(2, 2048, physical_kv_layout=True),
        chip=chip,
    )

    par_tp4 = rf.Parallel(tp=4, moe="ep", ep=4)
    mods = modules_by_name(
        csa2, par_tp4, rf.StepShape(batch=2, context=2048), dtypes, chip=chip
    )
    zero_mods = modules_by_name(
        csa2, par_tp4, rf.StepShape(batch=0, context=0), dtypes, chip=chip
    )
    expected_w_elems = 4.0 * csa2_layer_weight_elems(csa2, tp) + indexer_elems
    assert zero_mods["mla"].hbm_bytes == pytest.approx(
        memory.compute_w_attn(csa2, dtypes, par_tp4, rf.count_layer_types(csa2))
    )
    assert mods["mla"].fp8_flops == pytest.approx(
        float(MATMUL_FLOP_PER_MAC * 2) * expected_w_elems
    )


def test_hf_loader_mxfp8_ue8m0_int4_kv_and_ignore_list() -> None:
    """Verify mxfp8/ue8m0 block scaling, int4_per_token_head KV, and ignore lists."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")

    mxfp8_cfg = copy.deepcopy(base_cfg)
    mxfp8_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [32, 32],
    }
    dt_mx = rf.dtypes_from_hf_config(mxfp8_cfg)
    assert dt_mx.w_dense_dtype == "mxfp8"
    assert dt_mx.w_dense == pytest.approx(_FP8_UE8M0_32X32_EXPECTED, rel=_UNIT_BYTE_TOL)

    int4_cfg = copy.deepcopy(base_cfg)
    int4_cfg["quantization_config"] = {
        "quant_method": "fp8",
        "kv_cache_scheme": {"type": rf.INT4_PER_TOKEN_HEAD_KV_DTYPE, "num_bits": 4},
        "modules_to_not_convert": [f"model.layers.{i}.mlp" for i in range(60)],
    }
    dt_i4 = rf.dtypes_from_hf_config(int4_cfg)
    assert dt_i4.kv_dtype == rf.INT4_PER_TOKEN_HEAD_KV_DTYPE
    assert dt_i4.kv == pytest.approx(FP4_BYTES)

    ctrl_cfg = copy.deepcopy(int4_cfg)
    ctrl_qcfg = ctrl_cfg["quantization_config"]
    assert isinstance(ctrl_qcfg, dict)
    ctrl_qcfg.pop("modules_to_not_convert")
    dt_ctrl = rf.dtypes_from_hf_config(ctrl_cfg)
    assert dt_i4.w_dense == pytest.approx(dt_ctrl.w_dense)
    assert dt_i4.w_expert == pytest.approx(dt_ctrl.w_expert)
    assert dt_i4.w_aux == pytest.approx(FP8_BYTES)
    assert dt_ctrl.w_aux == pytest.approx(BF16_BYTES)
    assert dt_i4.lm_head == pytest.approx(BF16_BYTES)
    assert dt_ctrl.lm_head == pytest.approx(BF16_BYTES)

    audit = rf.audit_hf_config(int4_cfg)
    assert audit.onboarding_tier == "tier0_ready"


def test_pp_stage_slice_conservation_for_sparse_attn() -> None:
    """Verify slice_geometry_layers conserves weights and KV for MSA/QSA/CSA2."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    layout = rf.SeqKvLayout(2, 2048, physical_kv_layout=True)

    for geom, split in ((_base_msa_geometry(), 2), (_base_qsa_geometry(), 2)):
        par = rf.Parallel(tp=2, pp=2, moe="ep", ep=2)
        stages = [
            slice_geometry_layers(geom, 0, split),
            slice_geometry_layers(geom, split, geom.num_layers),
        ]
        assert_pp_stage_weight_conservation(
            geom, stages, dtypes, par, layout, chip=chip
        )


def test_hybrid_qsa_pp_stage_slice_conservation() -> None:
    """Verify PP stage slicing conserves weights, KV, and QSA state."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=2, moe="ep", ep=2)
    hybrid_qsa = _hybrid_qsa_geometry()
    stages = [
        slice_geometry_layers(hybrid_qsa, 0, 2),
        slice_geometry_layers(hybrid_qsa, 2, 4),
    ]
    assert_pp_stage_weight_conservation(
        hybrid_qsa,
        stages,
        fp8_dtypes,
        par,
        rf.SeqKvLayout(2, 1024, physical_kv_layout=True),
        chip=chip,
    )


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


def test_qsa_fixed_state_bytes_bf16_ring_invariance_and_tp_sharding() -> None:
    """Verify QSA ring state stays BF16-invariant and shards only indexer KV heads."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    bf16_kv_dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=BF16_BYTES)
    int4_kv_dtypes = rf.Dtypes(
        w_dense=FP8_BYTES,
        w_expert=MXFP4_BYTES,
        kv=FP4_BYTES,
        kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE,
    )
    qsa_only = _qsa_only_geometry()
    assert qsa_only.sparse_attn is not None
    layout = rf.SeqKvLayout(2, 0)
    expected_single = 2.0 * 2.0 * _QSA_FIXED_STATE_BYTES
    for dtypes_case in (fp8_dtypes, bf16_kv_dtypes, int4_kv_dtypes):
        for tp_deg, kv_split in ((1, 1), (2, 1), (2, 2)):
            par = rf.Parallel(tp=tp_deg, kv_split=kv_split)
            bd = rf.hbm_breakdown_per_core_bytes(
                qsa_only, dtypes_case, par, layout, chip=chip
            )
            assert bd.state == pytest.approx(expected_single)

    qsa_tp_span = replace(
        qsa_only, sparse_attn=replace(qsa_only.sparse_attn, dcp_span="tp")
    )
    bd_tp_span = rf.hbm_breakdown_per_core_bytes(
        qsa_tp_span, fp8_dtypes, rf.Parallel(tp=2, kv_split=2), layout, chip=chip
    )
    assert bd_tp_span.state == pytest.approx(expected_single)

    qsa_two_heads = replace(
        qsa_only, sparse_attn=replace(qsa_only.sparse_attn, indexer_kv_heads=2)
    )
    bd_h2_tp1 = rf.hbm_breakdown_per_core_bytes(
        qsa_two_heads, fp8_dtypes, rf.Parallel(tp=1), layout, chip=chip
    )
    bd_h2_tp2 = rf.hbm_breakdown_per_core_bytes(
        qsa_two_heads, fp8_dtypes, rf.Parallel(tp=2), layout, chip=chip
    )
    bd_h2_tp4 = rf.hbm_breakdown_per_core_bytes(
        qsa_two_heads, fp8_dtypes, rf.Parallel(tp=4), layout, chip=chip
    )
    assert bd_h2_tp2.state == pytest.approx(0.5 * bd_h2_tp1.state)
    assert bd_h2_tp4.state == pytest.approx(0.5 * bd_h2_tp1.state)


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
    qsa_read = _min_kv_bytes(
        qsa_only,
        qsa_i4_par,
        rf.StepShape(batch=2, context=1024),
        int4_kv_dtypes,
        "gqa",
    )
    kv_heads_rank = qsa_only.num_kv_heads // 2
    expected_i4_main_per_tok = (
        float(2 * qsa_only.head_dim * kv_heads_rank) * FP4_BYTES
        + float(kv_heads_rank) * _INT4_PTH_SCALE_BYTES_PER_HEAD
    )
    expected_qsa_i4_kv = 2.0 * float(2 * 1024) * expected_i4_main_per_tok
    assert qsa_read == pytest.approx(expected_qsa_i4_kv)
    qsa_read_hi = _min_kv_bytes(
        qsa_only, qsa_i4_par, rf.StepShape(batch=2, context=4096), int4_kv_dtypes, "gqa"
    )
    expected_qsa_hi = (
        2.0 * float(2 * qsa_only.qsa_budget) * expected_i4_main_per_tok
        + 2.0 * float(2 * 4096) * _QSA_COMP_K_BYTES
    )
    assert qsa_read_hi == pytest.approx(expected_qsa_hi)
    assert kv_bytes_per_token_per_layer(
        qsa_only, int4_kv_dtypes, rf.Parallel(tp=2), "gqa", physical=True, chip=chip
    ) == pytest.approx(expected_i4_main_per_tok + _QSA_COMP_K_BYTES)


def test_partial_frequency_msa_pp_conservation() -> None:
    """Verify partial-frequency MSA conserves KV, step HBM, and scores across PP."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=1, moe="ep", ep=2)
    base_msa = _base_msa_geometry()
    assert base_msa.sparse_attn is not None
    partial_msa = replace(
        base_msa,
        sparse_attn=replace(
            base_msa.sparse_attn,
            kv_source_layer_ids=(2, 3),
            index_source_layer_ids=(2, 3),
        ),
    )
    p_s0 = slice_geometry_layers(partial_msa, 0, 2)
    p_s1 = slice_geometry_layers(partial_msa, 2, 4)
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
    mla_no_ratio = next(
        mod
        for mod in rf.step_floor(csa_no_ratio, chip, par, shape, opts).modules
        if mod.name == "mla"
    )
    mla_with_ratio = next(
        mod
        for mod in rf.step_floor(csa_with_ratio, chip, par, shape, opts).modules
        if mod.name == "mla"
    )
    assert mla_with_ratio.hbm_bytes == pytest.approx(mla_no_ratio.hbm_bytes)
    assert mla_with_ratio.hbm_bytes_min == pytest.approx(mla_no_ratio.hbm_bytes_min)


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


def test_int4_per_token_head_scale_scales_with_kv_heads_per_rank() -> None:
    """Verify 4-bit KV scale bytes scale linearly with KV heads on rank and MSA pads."""
    chip = rf.CHIPS["tpu7x"]
    msa_geom = _base_msa_geometry()
    int4_dtypes = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    fp8_dtypes = rf.Dtypes(kv=FP8_BYTES, kv_dtype="fp8")

    b_h1 = kv_bytes_per_token_per_layer(
        msa_geom,
        int4_dtypes,
        rf.Parallel(tp=8, kv_split=1),
        "gqa",
        physical=True,
        chip=chip,
    )
    b_h2 = kv_bytes_per_token_per_layer(
        msa_geom,
        int4_dtypes,
        rf.Parallel(tp=8, kv_split=4),
        "gqa",
        physical=True,
        chip=chip,
    )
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

    sh_128 = rf.StepShape(batch=4, context=128)
    for mod_name in ("mla", "dsa"):
        read_fp4 = _min_kv_bytes(dsa_geom, par, sh_128, fp4_dt, mod_name)
        read_int4 = _min_kv_bytes(dsa_geom, par, sh_128, int4_dt, mod_name)
        assert (read_int4 - read_fp4) == pytest.approx(4.0 * 128.0 * FP32_BYTES)

    sh_512 = rf.StepShape(batch=4, context=512)
    dsa_read_fp4_hi = _min_kv_bytes(dsa_geom, par, sh_512, fp4_dt, "dsa")
    dsa_read_int4_hi = _min_kv_bytes(dsa_geom, par, sh_512, int4_dt, "dsa")
    assert (dsa_read_int4_hi - dsa_read_fp4_hi) == pytest.approx(
        4.0 * 256.0 * FP32_BYTES + 4.0 * 512.0 * INT4_INDEX_SCALE_BYTES
    )


def test_mxfp8_without_weight_block_size_uses_mxfp8_bytes() -> None:
    """quant_method=mxfp8 without weight_block_size defaults to MXFP8_BYTES."""
    cfg = load_locked_config("qwen3_5_397b_fp8.json")
    raw_text = cfg["text_config"]
    assert isinstance(raw_text, dict)
    mxfp8_cfg = {
        **cfg,
        "text_config": {**raw_text, "quantization_config": {"quant_method": "mxfp8"}},
    }
    dtypes = rf.dtypes_from_hf_config(mxfp8_cfg)
    assert dtypes.w_dense_dtype == "mxfp8"
    assert dtypes.w_dense == pytest.approx(MXFP8_BYTES, rel=_UNIT_BYTE_TOL)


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


def test_csa2_pp_slice_without_local_kv_source_keeps_index_topk_context() -> None:
    """Verify CSA2 non-source PP slices keep index_topk context and SWA trunk."""
    base = _base_csa2_geometry()
    assert base.sparse_attn is not None
    geom = replace(
        base,
        index_topk=256,
        sliding_window=1024,
        sparse_attn=replace(
            base.sparse_attn,
            kv_source_layer_ids=(3,),
            index_source_layer_ids=(1, 2, 3),
        ),
    )
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    shape = rf.StepShape(batch=4, rows_per_seq=1, context=4096)

    stage0 = slice_geometry_layers(geom, 0, 2)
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
    fl_at_topk = step.step_floor(
        stage0_no_swa,
        chip,
        par,
        replace(shape, context=geom.index_topk),
        step.FloorOptions(dtypes=dtypes),
    )
    assert mla_no_swa.bf16_flops == pytest.approx(
        next(m for m in fl_at_topk.modules if m.name == "mla").bf16_flops
    )
    dense_scores = float(
        4 * 4096 * MATMUL_FLOP_PER_MAC * (geom.num_heads // 4) * (512 + 128) * 2
    )
    assert mla_no_swa.bf16_flops < dense_scores
    assert mla_s0.bf16_flops > mla_ref.bf16_flops
    assert not stage0.sparse_attn.swa_only_csa2


@pytest.mark.parametrize("pcp_degree", [2, 4])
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
    par_pcp = rf.Parallel(tp=4, pcp=pcp_degree)

    gqa_geom = replace(_base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4)
    swa_geom = replace(
        gqa_geom, layer_types=("sliding_attention",) * 4, sliding_window=256
    )
    gqa_i4_b = float(2 * 1 * 128) * FP4_BYTES + _INT4_PTH_SCALE_BYTES_PER_HEAD
    msa_i4_b = gqa_i4_b + float(128) * FP4_BYTES + INT4_INDEX_SCALE_BYTES
    qsa_fp8_b = float(2 * 1 * 128) * FP8_BYTES + _QSA_COMP_K_BYTES
    for geom, mod_name, dtypes, eff_tok, expected_b_min in (
        (gqa_geom, "gqa", int4_dt, 1024.0, gqa_i4_b),
        (swa_geom, "swa", int4_dt, 256.0, gqa_i4_b),
        (_base_msa_geometry(), "gqa", int4_dt, 1024.0, msa_i4_b),
        (_base_qsa_geometry(), "gqa", fp8_dt, 1024.0, qsa_fp8_b),
    ):
        mods = modules_by_name(geom, par_pcp, pre_shape, dtypes, chip=chip)
        pcp_payload = sum(
            c.payload for c in mods[mod_name].collectives if c.name == "pcp_kv_ag"
        )
        assert pcp_payload == pytest.approx(4.0 * eff_tok * expected_b_min)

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
    csa_mods = modules_by_name(csa_geom, par_pcp, pre_shape, int4_dt, chip=chip)
    csa_pcp_payload = sum(
        c.payload for c in csa_mods["mla"].collectives if c.name == "pcp_kv_ag"
    )
    b_latent_min = float(512 + 64) * FP4_BYTES + FP32_BYTES
    b_idx_min = float(128) * FP4_BYTES + INT4_INDEX_SCALE_BYTES
    expected_csa_pcp = (
        1.0 * 1024.0 * b_latent_min + 3.0 * 1024.0 * b_idx_min + 4.0 * 128.0 * 1024.0
    )
    assert csa_pcp_payload == pytest.approx(expected_csa_pcp)


def test_ffn_dense_unpack_follows_ffn_dense_dtype_not_attn_dense() -> None:
    """Verify unpack FLOPs on shared-expert and dense MLP follow ffn_dense."""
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


def test_moe_quant_algo_validation_and_role_override_pricing() -> None:
    """Verify moe_quant_algo/format fail closed and price overrides."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    for bad_algo in ("TOTALLY_BOGUS", "INT4_AWQ", "W4A16"):
        cfg_bad = dict(base_cfg)
        raw_qcfg = cfg_bad["quantization_config"]
        assert isinstance(raw_qcfg, dict)
        cfg_bad["quantization_config"] = {**raw_qcfg, "moe_quant_algo": bad_algo}
        audit = rf.audit_hf_config(cfg_bad)
        assert audit.onboarding_tier != "tier0_ready"
        with pytest.raises((ValueError, rf.UnsupportedArchitectureError)):
            rf.dtypes_from_hf_config(cfg_bad)

    raw_base_qcfg = base_cfg["quantization_config"]
    assert isinstance(raw_base_qcfg, dict)
    dt_bf16 = rf.dtypes_from_hf_config(
        {**base_cfg, "quantization_config": {**raw_base_qcfg, "moe_quant_algo": "BF16"}}
    )
    assert dt_bf16.w_expert == pytest.approx(BF16_BYTES)
    assert dt_bf16.w_expert_dtype == "bfloat16"

    cfg_nv = dict(load_locked_config("glm_5_2_nvfp4.json"))
    raw_nv_qcfg = cfg_nv["quantization_config"]
    assert isinstance(raw_nv_qcfg, dict)
    dt_nv = rf.dtypes_from_hf_config(
        {**cfg_nv, "quantization_config": {**raw_nv_qcfg, "moe_quant_algo": "FP8"}}
    )
    assert dt_nv.w_expert == pytest.approx(FP8_BYTES)
    assert dt_nv.w_expert_dtype == "fp8"

    cfg_contra = {
        **base_cfg,
        "quantization_config": {
            "quant_method": "mxfp8",
            "moe_quant_algo": "FP8",
            "moe_quant_format": "nvfp4-pack-quantized",
        },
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


def test_validation_guards_sparse_attn_and_aliases() -> None:
    """Verify SparseAttnSpec guards and HF alias conflict detection."""
    with pytest.raises(ValueError, match=r"SparseAttnSpec\.o_groups"):
        rf.SparseAttnSpec(kind="csa2", o_groups=0)
    with pytest.raises(ValueError, match=r"SparseAttnSpec\.indexer_kv_heads"):
        rf.SparseAttnSpec(kind="qsa", indexer_kv_heads=0)
    with pytest.raises(ValueError, match=r"SparseAttnSpec\.dcp_span"):
        rf.SparseAttnSpec(kind="msa", dcp_span="bad_span")
    bad_kind: Any = "bad_kind"
    with pytest.raises(ValueError, match=r"SparseAttnSpec\.kind"):
        rf.SparseAttnSpec(kind=bad_kind)

    cfg_conflict = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    raw_text = cfg_conflict["text_config"]
    assert isinstance(raw_text, dict)
    raw_text["attn_output_gate"] = True
    raw_text["attention_output_gate"] = False
    with pytest.raises(ValueError, match="Conflicting attention output gate flags"):
        rf.from_hf_config(cfg_conflict)

    cfg_enc = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    raw_enc_text = cfg_enc["text_config"]
    assert isinstance(raw_enc_text, dict)
    raw_enc_text["is_encoder_decoder"] = True
    with pytest.raises(rf.UnsupportedArchitectureError, match="is_encoder_decoder"):
        rf.from_hf_config(cfg_enc)

    cfg_reward = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    raw_r_text = cfg_reward["text_config"]
    assert isinstance(raw_r_text, dict)
    raw_r_text["num_reward_heads"] = 1
    with pytest.raises(rf.UnsupportedArchitectureError, match="num_reward_heads"):
        rf.from_hf_config(cfg_reward)


@pytest.mark.parametrize(
    ("fixture_name", "patch_key", "patch_val", "match_re"),
    [
        ("qwen3_5_397b_fp8.json", "layer_types", ["csa2"] * 60, "CSA2 layer token"),
        (
            "glm_5_2_fp8.json",
            "sparse_attention_config",
            {"use_sparse_attention": True},
            "MSA sparse_attention_config",
        ),
        ("glm_5_2_fp8.json", "indexer_budget", 2048, "QSA indexer_budget"),
    ],
)
def test_fail_closed_primitive_allowlist_blocks_unlisted_sparse_keys(
    fixture_name: str,
    patch_key: str,
    patch_val: object,
    match_re: str,
) -> None:
    """Verify ModelSpec.allowed_primitives fails closed for unlisted sparse keys."""
    cfg = copy.deepcopy(load_locked_config(fixture_name))
    target = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg
    assert isinstance(target, dict)
    target[patch_key] = patch_val
    assert rf.audit_hf_config(cfg).onboarding_tier != "tier0_ready"
    with pytest.raises(rf.UnsupportedArchitectureError, match=match_re):
        rf.from_hf_config(cfg)


def test_sparse_gqa_and_csa2_cached_prefill_strict_kv_capped() -> None:
    """Verify MSA/QSA/CSA2 cached prefill strict KV reads honor sparse caps."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, ep=8, moe="ep")
    prefill_len = 131072
    cached_pre = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=prefill_len,
        prefix_hit_rate=1.0 - 1.0 / float(prefill_len),
    )

    msa = _base_msa_geometry()
    msa_gqa_min = _min_kv_bytes(msa, par, cached_pre, dtypes, "gqa")
    msa_dense_min = _min_kv_bytes(
        replace(msa, sparse_attn=None, layer_types=("full_attention",) * 4),
        par,
        cached_pre,
        dtypes,
        "gqa",
    )
    assert msa_gqa_min < msa_dense_min

    csa2 = _csa2_40_geometry()
    csa_mla_min = _min_kv_bytes(csa2, par, cached_pre, dtypes, "mla")
    csa_nocap = _min_kv_bytes(
        replace(
            csa2,
            sparse_attn=replace(csa2.sparse_attn, candidate_scan_cap=0)
            if csa2.sparse_attn is not None
            else None,
        ),
        par,
        cached_pre,
        dtypes,
        "mla",
    )
    assert csa_mla_min < csa_nocap

    qsa_all = _base_qsa_geometry()
    assert qsa_all.sparse_attn is not None
    qsa_hybrid = replace(
        qsa_all,
        sparse_attn=replace(
            qsa_all.sparse_attn,
            kv_source_layer_ids=(0, 1),
            index_source_layer_ids=(0, 1),
        ),
    )
    qsa_all_min = _min_kv_bytes(qsa_all, par, cached_pre, dtypes, "gqa")
    qsa_hyb_min = _min_kv_bytes(qsa_hybrid, par, cached_pre, dtypes, "gqa")
    assert qsa_hyb_min > qsa_all_min


def test_sparse_gqa_indexer_score_flops_dcp_and_strict_heads() -> None:
    """Verify MSA/QSA indexer FLOPs scale with DCP and shard heads by TP."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    msa = _base_msa_geometry()
    par_tp4 = rf.Parallel(tp=4, kv_split=1)
    par_tp4_dcp2 = rf.Parallel(tp=4, kv_split=2)
    shape = rf.StepShape(batch=4, rows_per_seq=1, context=8192)
    zero = rf.StepShape(batch=0, rows_per_seq=0, context=0)

    gqa_k1 = next(
        m
        for m in rf.pass_costs(msa, par_tp4, shape, dtypes, chip=chip)
        if m.name == "gqa"
    )
    gqa_k2 = next(
        m
        for m in rf.pass_costs(msa, par_tp4_dcp2, shape, dtypes, chip=chip)
        if m.name == "gqa"
    )
    assert gqa_k1.fp8_flops > gqa_k2.fp8_flops
    assert gqa_k2.strict_fp8_flops == pytest.approx(gqa_k1.strict_fp8_flops, rel=1e-12)
    # Attention strict FLOPs bucket to FP8 while nominal keeps BF16; compare time.
    k2_floor = rf.step.combine_modules((gqa_k2,), chip, parallel=par_tp4_dcp2)
    assert k2_floor.matmul_bound_s <= k2_floor.matmul_s
    assert gqa_k1.strict_fp8_flops < gqa_k1.fp8_flops

    msa_i0 = next(
        m
        for m in rf.pass_costs(msa, par_tp4, zero, dtypes, chip=chip)
        if m.name == "gqa"
    )
    assert msa_i0.hbm_bytes_min is not None
    assert msa_i0.hbm_bytes_min < msa_i0.hbm_bytes


def test_csa2_prefix_collectives_pp8_ceil_and_dcp_merge_count() -> None:
    """Verify CSA2 prefix collectives ceil per stage and emit exact DCP counts."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    csa_40 = _csa2_40_geometry()
    par_pp8 = rf.Parallel(tp=4, pp=8, kv_split=2)
    pre_shape = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=16384, prefix_hit_rate=0.5
    )
    mla_mod = modules_by_name(csa_40, par_pp8, pre_shape, dtypes, chip=chip)["mla"]
    gather_counts = {
        round(coll.payload): count
        for coll, count in mla_mod.unique_collectives
        if coll.name == "dcp_kv_ag"
    }
    b_latent = float(_CSA2_HEAD_DIM - _CSA2_ROPE_DIM) * FP8_BYTES + (
        float(_CSA2_ROPE_DIM) * BF16_BYTES
    )
    assert gather_counts == {
        round(8192.0 * b_latent): 1,
        round(8192.0 * _CSA2_INDEX_BYTES): 4,
        round(128.0 * float(_CSA2_HEAD_DIM) * BF16_BYTES): 5,
    }
    assert all(
        c.name not in ("dcp_q_ag", "dcp_lse_ag", "dcp_out_rs")
        for c in mla_mod.collectives
    )

    prefill_hi = 131072
    hi_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=prefill_hi,
        prefix_hit_rate=1.0 - 1.0 / float(prefill_hi),
    )
    mla_hi = modules_by_name(csa_40, par_pp8, hi_shape, dtypes, chip=chip)["mla"]
    hi_dcp = {
        coll.name: (count, round(coll.payload))
        for coll, count in mla_hi.unique_collectives
        if coll.name.startswith("dcp_")
    }
    assert hi_dcp == {
        "dcp_q_ag": (5, round(2.0 * 16.0 * _CSA2_HEAD_DIM * ACTIVATION_BYTES_BF16)),
        "dcp_lse_ag": (5, round(2.0 * 16.0 * FP32_BYTES)),
        "dcp_out_rs": (
            5,
            round(2.0 * 16.0 * csa_40.v_head_dim * ACTIVATION_BYTES_BF16),
        ),
    }


def test_csa2_swa_decode_strict_dedups_shared_prefix() -> None:
    """Verify CSA2 decode HBM min-bytes deduplicates shared_prefix_tokens inside SWA."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    csa = _base_csa2_geometry()
    par = rf.Parallel(tp=4)
    sh_unshared = rf.StepShape(
        batch=8, rows_per_seq=1, context=128, shared_prefix_tokens=0
    )
    sh_shared = rf.StepShape(
        batch=8, rows_per_seq=1, context=128, shared_prefix_tokens=128
    )
    r_unshared = _min_kv_bytes(csa, par, sh_unshared, dtypes, "mla")
    r_shared = _min_kv_bytes(csa, par, sh_shared, dtypes, "mla")
    assert r_shared < r_unshared


def test_slice_geometry_layers_preserves_mtp_layers_additivity() -> None:
    """Verify slice_geometry_layers attaches mtp_layers only to the final PP stage."""
    geom = _base_csa2_geometry()
    assert geom.mtp_layers == 1
    stage0 = slice_geometry_layers(geom, 0, 2)
    stage1 = slice_geometry_layers(geom, 2, 4)
    assert stage0.mtp_layers == 0
    assert stage1.mtp_layers == 1
    assert stage0.sparse_attn is not None
    assert stage1.sparse_attn is not None
    assert stage0.sparse_attn.ced_handoff_at_end
    assert stage1.sparse_attn.ced_post_only


def test_qwen38_hc_lowrank_both_sublayers_and_mixer_oracle() -> None:
    """Verify dual-sublayer HC low-rank weights, final mixer, and MTP HC accounting."""
    geom = rf.ModelGeometry(
        hidden=2048,
        num_layers=4,
        layer_types=("gqa",) * 4,
        num_heads=16,
        num_kv_heads=2,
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
        dense_inter=4096,
        vocab=32000,
        mtp_layers=1,
        hc_mult=4,
        hc_lowrank=32,
    )
    tp = 2
    per_layer_hc = 2 * 2 * 2048 * 32 * 4 + 2 * (4**2) * 2048
    mixer_hc = 2 * 2048 * 32 * 4
    expected_hc_params = float(4 * per_layer_hc + mixer_hc)
    params = rf.param_counts(geom)
    assert params.hc == pytest.approx(expected_hc_params)
    params_no_hc = rf.param_counts(replace(geom, hc_mult=1, hc_lowrank=0))
    assert params.mtp == pytest.approx(params_no_hc.mtp + float(per_layer_hc))

    dtypes = rf.Dtypes(w_dense=BF16_BYTES, lm_head=BF16_BYTES, kv=BF16_BYTES)
    layout = rf.SeqKvLayout(2, 512)
    hbm_mtp1 = rf.hbm_breakdown_per_core_bytes(geom, dtypes, rf.Parallel(tp=tp), layout)
    hbm_mtp0 = rf.hbm_breakdown_per_core_bytes(
        replace(geom, mtp_layers=0), dtypes, rf.Parallel(tp=tp), layout
    )
    no_hc_delta = (
        rf.hbm_breakdown_per_core_bytes(
            replace(geom, hc_mult=1, hc_lowrank=0), dtypes, rf.Parallel(tp=tp), layout
        ).weights
        - rf.hbm_breakdown_per_core_bytes(
            replace(geom, hc_mult=1, hc_lowrank=0, mtp_layers=0),
            dtypes,
            rf.Parallel(tp=tp),
            layout,
        ).weights
    )
    assert (hbm_mtp1.weights - hbm_mtp0.weights) == pytest.approx(
        no_hc_delta + float(per_layer_hc) * BF16_BYTES / float(tp)
    )
    par_pp2 = rf.Parallel(tp=tp, pp=2)
    stages = [slice_geometry_layers(geom, 0, 2), slice_geometry_layers(geom, 2, 4)]
    assert_pp_stage_weight_conservation(geom, stages, dtypes, par_pp2, layout)


def test_csa2_rope_not_double_counted_oracle() -> None:
    """Verify packed CSA2 NoPE+RoPE width uses head_dim without adding qk_rope again."""
    csa2 = _base_csa2_geometry()
    dtypes = rf.Dtypes(w_dense=BF16_BYTES, kv=BF16_BYTES, kv_dtype="bf16")
    par = rf.Parallel(tp=4)
    raw_b = kv_bytes_per_token_per_layer(csa2, dtypes, par, "dsa", physical=False)
    expected_b = float(_CSA2_HEAD_DIM) * BF16_BYTES + _CSA2_INDEX_BYTES
    assert raw_b == pytest.approx(expected_b)


def test_partial_freq_msa_qsa_dcp_pcp_pp_conservation() -> None:
    """Verify partial-freq MSA/QSA conserve stage weights and KV on DCP+PCP+PP."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4, pp=2, pcp=2, kv_split=2, moe="ep", ep=4)
    base_msa = _base_msa_geometry()
    assert base_msa.sparse_attn is not None
    p_msa = replace(
        base_msa,
        sparse_attn=replace(
            base_msa.sparse_attn,
            kv_source_layer_ids=(2, 3),
            index_source_layer_ids=(2, 3),
        ),
    )
    stages = [slice_geometry_layers(p_msa, 0, 2), slice_geometry_layers(p_msa, 2, 4)]
    assert_pp_stage_weight_conservation(
        p_msa, stages, dtypes, par, rf.SeqKvLayout(2, 4096), chip=chip
    )


def test_sparse_layer_token_and_csa2_validation_gates() -> None:
    """Verify invalid CSA2/layer_types declarations fail closed."""
    base_glm = load_locked_config("glm_5_2_fp8.json")
    cfg_empty_csa = copy.deepcopy(base_glm)
    cfg_empty_csa["kv_source_layer_ids"] = []
    cfg_empty_csa["index_source_layer_ids"] = []
    with pytest.raises((ValueError, rf.UnsupportedArchitectureError)):
        rf.from_hf_config(cfg_empty_csa)
    with pytest.raises(ValueError, match="non-empty"):
        geometry_mod._validate_modeled_attention_variants(
            {
                "num_hidden_layers": 4,
                "kv_source_layer_ids": [],
                "index_source_layer_ids": [],
            },
            allow_csa2=True,
        )

    with pytest.raises(ValueError, match=r"Negative|>= 0"):
        rf.SparseAttnSpec(kind="csa2", kv_source_layer_ids=(-1,))
    with pytest.raises(ValueError, match=">= 0"):
        rf.SparseAttnSpec(kind="csa2", index_source_layer_ids=(-2,))


def test_msa_qsa_and_kv_scheme_validation_and_layout() -> None:
    """Verify malformed kv_cache_scheme mappings and QSA keys fail closed."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    for bad_kv in (
        {"type": "fp8", "num_bits": 4},
        {"type": "", "num_bits": 8},
        {"num_bits": 12},
        "",
    ):
        cfg_bad = copy.deepcopy(base_cfg)
        raw_text = cfg_bad["text_config"]
        assert isinstance(raw_text, dict)
        raw_text["quantization_config"] = {
            "quant_method": "fp8",
            "kv_cache_scheme": bad_kv,
        }
        with pytest.raises((ValueError, TypeError)):
            rf.dtypes_from_hf_config(cfg_bad)

    assert sparse_gqa_index_layer_weight_elems(_base_qsa_geometry(), 2, strict=True) < (
        sparse_gqa_index_layer_weight_elems(_base_qsa_geometry(), 2, strict=False)
    )


def test_balanced_pp_stage_ranges_front_loads_remainder_layers() -> None:
    """Verify balanced_pp_stage_ranges assigns remainder layers to earliest stages."""
    expected_60_8 = (
        (0, 8),
        (8, 16),
        (16, 24),
        (24, 32),
        (32, 39),
        (39, 46),
        (46, 53),
        (53, 60),
    )
    expected_10_3 = ((0, 4), (4, 7), (7, 10))
    layers_60 = 60
    pp_8 = 8
    layers_10 = 10
    pp_3 = 3
    assert balanced_pp_stage_ranges(layers_60, pp_8) == expected_60_8
    assert balanced_pp_stage_ranges(layers_10, pp_3) == expected_10_3
    assert partition.balanced_pp_partition(layers_60, pp_8) == (8, 8, 8, 8, 7, 7, 7, 7)
    assert partition.balanced_pp_partition(layers_10, pp_3) == (4, 3, 3)


_BLOCK_128_FP8_BYTES = FP8_BYTES + FP8_BLOCK_SCALE_BYTES / (128.0 * 128.0)
_BLOCK_128_UE8M0_BYTES = FP8_BYTES + FP8_BYTES / (128.0 * 128.0)
_SPARSE_FLOAT_FIELDS: tuple[str, ...] = (
    "candidate_scan_cap",
    "index_record_bytes",
    "compressed_key_bytes_per_tok",
    "sparse_block_size",
    "sparse_topk_blocks",
    "sparse_local_block",
    "ced_boundary",
    "swa_bytes_per_tok",
    "o_lora_rank",
    "fixed_state_page_bytes",
)


def _msa_sparse_cfg(**overrides: object) -> dict[str, object]:
    """Return a minimal valid MSA sparse_attention_config mapping."""
    base: dict[str, object] = {
        "use_sparse_attention": True,
        "sparse_num_index_heads": 8,
        "sparse_index_dim": 128,
        "sparse_block_size": 64,
        "sparse_topk_blocks": 32,
    }
    return {**base, **overrides}


def _synth_identity_cfg(**overrides: object) -> dict[str, object]:
    """Return a minimal dense GQA HF config for _extract_geometry_for_identity."""
    base: dict[str, object] = {
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
    }
    return {**base, **overrides}


def test_memory_mtp_sparse_and_hc_conservation() -> None:
    """Verify MTP clears sparse_attn, skips extra HC mixer, and conserves PP KV."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, pp=2, moe="ep", ep=2)
    layout = rf.SeqKvLayout(2, 1024, physical_kv_layout=False, include_mtp_kv=True)
    msa = _base_msa_geometry()
    assert msa.sparse_attn is not None
    msa_mtp = replace(
        msa,
        mtp_layers=1,
        sparse_attn=replace(msa.sparse_attn, index_source_layer_ids=(0, 1)),
    )
    csa2_mtp = replace(_base_csa2_geometry(), mtp_layers=1)
    qsa_mtp = _qsa_only_geometry()
    assert qsa_mtp.sparse_attn is not None
    qsa_mtp = replace(
        qsa_mtp,
        mtp_layers=1,
        sparse_attn=replace(qsa_mtp.sparse_attn, index_source_layer_ids=(0,)),
    )
    for geom, split in ((msa_mtp, 2), (csa2_mtp, 2), (qsa_mtp, 1)):
        stages = [
            slice_geometry_layers(geom, 0, split),
            slice_geometry_layers(geom, split, geom.num_layers),
        ]
        assert_pp_stage_weight_conservation(geom, stages, dtypes, par, layout)

    csa_par = rf.Parallel(tp=2)
    lin_on, _ = memory.kv_bytes_per_core_parts(
        csa2_mtp, dtypes, csa_par, 0, physical=False, include_mtp_kv=True
    )
    lin_off, _ = memory.kv_bytes_per_core_parts(
        csa2_mtp, dtypes, csa_par, 0, physical=False, include_mtp_kv=False
    )
    expected_mla = kv_bytes_per_token_per_layer(
        csa2_mtp, dtypes, csa_par, "mla", physical=False
    )
    assert (lin_on - lin_off) == pytest.approx(expected_mla)

    hc_base = replace(_base_msa_geometry(), sparse_attn=None, hc_mult=2, hc_lowrank=16)
    p1 = rf.param_counts(replace(hc_base, mtp_layers=1)).mtp
    p2 = rf.param_counts(replace(hc_base, mtp_layers=2)).mtp
    assert p2 == pytest.approx(2.0 * p1)


def test_memory_csa2_validation_and_zero_layer_hc_and_indexer_oracle() -> None:
    """Verify CSA2 index_topk=0 parity, invalid MLA dims, L=0 HC, and indexers."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2)
    csa_no_topk = replace(_base_csa2_geometry(), index_topk=0, mtp_layers=0)
    w_attn = memory.compute_w_attn(
        csa_no_topk, dtypes, par, rf.count_layer_types(csa_no_topk)
    )
    mla_mod = next(
        mod
        for mod in modules.pass_costs(csa_no_topk, par, rf.StepShape(batch=0), dtypes)
        if mod.name == "mla"
    )
    assert w_attn == pytest.approx(mla_mod.hbm_bytes)

    bad_csa = replace(csa_no_topk, head_dim=0, kv_lora_rank=0)
    with pytest.raises(ValueError, match="kv_lora_rank"):
        memory.compute_w_attn(bad_csa, dtypes, par, rf.count_layer_types(bad_csa))

    hc_zero = replace(
        _base_msa_geometry(), num_layers=0, layer_types=(), hc_mult=2, hc_lowrank=16
    )
    assert memory._compute_w_hc(hc_zero, dtypes, 2, 1, include_mixer=True) == 0.0

    for geom in (_base_msa_geometry(), _base_qsa_geometry()):
        assert geom.sparse_attn is not None
        no_idx = replace(
            geom, sparse_attn=replace(geom.sparse_attn, index_source_layer_ids=())
        )
        delta = memory.compute_w_attn(
            geom, dtypes, par, rf.count_layer_types(geom)
        ) - memory.compute_w_attn(no_idx, dtypes, par, rf.count_layer_types(no_idx))
        idx_kv_h = geom.sparse_attn.indexer_kv_heads
        expected_layer = float(
            geom.hidden * (geom.index_n_heads + idx_kv_h) * geom.index_head_dim
        )
        expected_strict = float(
            geom.hidden
            * (max(1, geom.index_n_heads // par.tp) + idx_kv_h)
            * geom.index_head_dim
        )
        assert sparse_gqa_index_layer_weight_elems(geom, par.tp) == pytest.approx(
            expected_layer
        )
        assert sparse_gqa_index_layer_weight_elems(
            geom, par.tp, strict=True
        ) == pytest.approx(expected_strict)
        expected = (
            float(len(geom.sparse_attn.index_source_layer_ids))
            * expected_layer
            * FP8_BYTES
        )
        assert delta == pytest.approx(expected)
    csa_ref = _base_csa2_geometry()
    q_in = csa_ref.q_lora_rank or csa_ref.hidden
    assert modules.dsa_indexer_layer_weight_elems(csa_ref) == pytest.approx(
        float(
            q_in * csa_ref.index_n_heads * csa_ref.index_head_dim
            + csa_ref.hidden * csa_ref.index_head_dim
            + csa_ref.hidden * csa_ref.index_n_heads
        )
    )


@pytest.mark.parametrize(
    ("extra_qcfg", "expected_w", "expected_lbl"),
    [
        ({"moe_quant_algo": "FP8"}, FP8_BYTES, "fp8"),
        ({"moe_quant_format": "fp8-quantized"}, FP8_BYTES, "fp8"),
        ({"moe_quant_format": "mxfp8"}, MXFP8_BYTES, "mxfp8"),
        ({"moe_quant_format": "int8"}, INT8_BYTES, "int8"),
        ({"moe_quant_algo": "mxfp8"}, MXFP8_BYTES, "mxfp8"),
        ({"expert_dtype": "fp4", "moe_quant_algo": "FP8"}, FP8_BYTES, "fp8"),
    ],
)
def test_hf_loader_moe_quant_override_clears_stale_fields(
    extra_qcfg: dict[str, object],
    expected_w: float,
    expected_lbl: str,
) -> None:
    """Verify moe_quant_algo/format clear inherited base quant and expert_dtype."""
    ct_nvfp4: dict[str, object] = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"num_bits": 4, "type": "float", "group_size": 16},
            }
        },
    }
    dt = rf.dtypes_from_hf_config(
        {"torch_dtype": "bfloat16", "quantization_config": {**ct_nvfp4, **extra_qcfg}},
        serving_bound=False,
    )
    assert dt.w_expert == pytest.approx(expected_w)
    assert dt.w_expert_dtype == expected_lbl

    dt_mo = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "moe_quant_format": "fp8-quantized",
            },
        },
        serving_bound=False,
    )
    assert dt_mo.w_expert == pytest.approx(FP8_BYTES)
    assert dt_mo.w_expert_dtype == "fp8"

    dt_act = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "g0": {
                        "targets": ["Linear"],
                        "weights": {"num_bits": 8, "type": "float"},
                        "input_activations": {"num_bits": 8, "type": "float"},
                    },
                    "g1": {
                        "targets": ["MoE"],
                        "weights": {"num_bits": 4, "type": "float", "group_size": 16},
                        "input_activations": {"num_bits": 4, "type": "float"},
                    },
                },
                "moe_quant_algo": "BF16",
            },
        },
        serving_bound=False,
    )
    assert dt_act.act == "a8"


@pytest.mark.parametrize(
    ("qcfg", "exp_dense", "exp_dense_lbl", "exp_expert", "exp_expert_lbl"),
    [
        ({"quant_algo": "mxfp8"}, MXFP8_BYTES, "mxfp8", MXFP8_BYTES, "mxfp8"),
        (
            {"quant_method": "compressed-tensors", "format": "mxfp8"},
            MXFP8_BYTES,
            "mxfp8",
            MXFP8_BYTES,
            "mxfp8",
        ),
        (
            {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "moe_quant_algo": "FP8",
            },
            _BLOCK_128_FP8_BYTES,
            "fp8_block",
            _BLOCK_128_FP8_BYTES,
            "fp8_block",
        ),
        (
            {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "moe_quant_algo": "FP8_E4M3",
            },
            _BLOCK_128_FP8_BYTES,
            "fp8_block",
            _BLOCK_128_FP8_BYTES,
            "fp8_block",
        ),
        (
            {
                "quant_method": "mxfp8",
                "weight_block_size": [32, 32],
                "moe_quant_algo": "mxfp8",
            },
            FP8_UE8M0_32X32_BYTES,
            "mxfp8",
            FP8_UE8M0_32X32_BYTES,
            "mxfp8",
        ),
        (
            {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4",
            },
            FP8_UE8M0_32X32_BYTES,
            "fp8_block",
            MXFP4_BYTES,
            "mxfp4",
        ),
        (
            {"quant_method": "fp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]},
            MXFP8_BYTES,
            "fp8_block",
            MXFP8_BYTES,
            "fp8_block",
        ),
        (
            {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [128, 128],
            },
            _BLOCK_128_UE8M0_BYTES,
            "fp8_block",
            _BLOCK_128_UE8M0_BYTES,
            "fp8_block",
        ),
    ],
)
def test_hf_loader_mxfp8_and_scale_fmt_pricing_parity(
    qcfg: dict[str, object],
    exp_dense: float,
    exp_dense_lbl: str,
    exp_expert: float,
    exp_expert_lbl: str,
) -> None:
    """Verify dense/expert MXFP8, FP8/FP8_E4M3 block-scale, and ue8m0 block pricing."""
    dt = rf.dtypes_from_hf_config(
        {"torch_dtype": "bfloat16", "quantization_config": qcfg}, serving_bound=False
    )
    assert dt.w_dense == pytest.approx(exp_dense)
    assert dt.w_dense_dtype == exp_dense_lbl
    assert dt.w_expert == pytest.approx(exp_expert)
    assert dt.w_expert_dtype == exp_expert_lbl


@pytest.mark.parametrize(
    ("bad_qcfg", "match_re"),
    [
        ({"quant_method": "fp8", "scale_fmt": "bogus"}, "scale_fmt"),
        ({"quant_method": "fp8", "scale_fmt": "ue8m0"}, "weight_block_size"),
        (
            {
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [32, 32],
                "scale_bytes": 4.0,
            },
            "scale_bytes",
        ),
        (
            {
                "moe_quant_algo": "FP8",
                "quantization": {
                    "quant_method": "fp8",
                    "moe_quant_format": "nvfp4-pack-quantized",
                },
            },
            "Contradictory",
        ),
    ],
)
def test_hf_loader_scale_fmt_and_nested_quant_fail_closed(
    bad_qcfg: dict[str, object],
    match_re: str,
) -> None:
    """Verify invalid scale_fmt and nested moe_quant contradictions fail closed."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    bad_cfg = {**base_cfg, "quantization_config": bad_qcfg}
    audit = rf.audit_hf_config(bad_cfg)
    assert audit.onboarding_tier == "tier1_config_needed"
    assert audit.geometry is None
    with pytest.raises(ValueError, match=match_re):
        rf.dtypes_from_hf_config(bad_cfg)


def test_hf_loader_string_int4_kv_non_mapping_sparse_and_family_pairs() -> None:
    """Verify string int4_per_token_head KV, non-mapping sparse cfg, and moe pairs."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    dt_str = rf.dtypes_from_hf_config(
        {
            **base_cfg,
            "quantization_config": {
                "quant_method": "fp8",
                "kv_cache_scheme": rf.INT4_PER_TOKEN_HEAD_KV_DTYPE,
            },
        },
        serving_bound=False,
    )
    assert dt_str.kv == pytest.approx(FP4_BYTES)
    assert dt_str.kv_dtype == rf.INT4_PER_TOKEN_HEAD_KV_DTYPE

    bad_sparse_audit = rf.audit_hf_config(
        {**base_cfg, "sparse_attention_config": ["not_a_mapping"]}
    )
    assert bad_sparse_audit.onboarding_tier == "tier1_config_needed"

    for algo, fmt in (
        ("BF16", "int-quantized"),
        ("BF16", "pack-quantized"),
        ("BF16", "float-quantized"),
        ("FP8", "awq"),
        ("FP8", "gptq"),
        ("FP8", "int-quantized"),
    ):
        with pytest.raises(ValueError, match="Contradictory"):
            hf_loader._validate_moe_quant_pair_consistency(algo, fmt)
    hf_loader._validate_moe_quant_pair_consistency("FP8", "float-quantized")


@pytest.mark.parametrize("field_name", _SPARSE_FLOAT_FIELDS)
@pytest.mark.parametrize("bad_val", [-1, float("nan"), float("inf")])
def test_sparse_attn_spec_rejects_negative_and_non_finite(
    field_name: str,
    bad_val: float,
) -> None:
    """Verify all 10 SparseAttnSpec numeric fields reject negative/NaN/inf values."""
    kwargs: dict[str, Any] = {"kind": "csa2", field_name: bad_val}
    with pytest.raises(ValueError, match="numeric fields"):
        rf.SparseAttnSpec(**kwargs)


def test_geometry_slice_bounds_ced_ple_and_balanced_pp_boundaries() -> None:
    """Verify slice bounds, empty tail mtp, CED handoff, PLE tokens, and PP clamps."""
    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None
    csa_b1 = replace(csa, sparse_attn=replace(csa.sparse_attn, ced_boundary=1))
    full_slice = slice_geometry_layers(csa_b1, 0, 4)
    assert full_slice.sparse_attn == csa_b1.sparse_attn
    assert slice_geometry_layers(csa_b1, 0, 1).sparse_attn == replace(
        csa_b1.sparse_attn,
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(),
        ced_boundary=0,
        ced_handoff_at_end=True,
    )
    csa_end = replace(
        csa,
        sparse_attn=replace(csa.sparse_attn, ced_boundary=0, ced_handoff_at_end=True),
    )
    assert slice_geometry_layers(csa_end, 0, 4).sparse_attn == csa_end.sparse_attn
    end_head = slice_geometry_layers(csa_end, 0, 2).sparse_attn
    end_tail = slice_geometry_layers(csa_end, 2, 4).sparse_attn
    end_empty = slice_geometry_layers(csa_end, 4, 4).sparse_attn
    assert end_head is not None
    assert not end_head.ced_handoff_at_end
    assert end_tail is not None
    assert end_tail.ced_handoff_at_end
    assert end_empty is not None
    assert not end_empty.ced_handoff_at_end
    csa_no_end = replace(
        csa_end,
        sparse_attn=replace(csa.sparse_attn, ced_boundary=0, ced_handoff_at_end=False),
    )
    assert partition._layer_extra_key(csa_end, 3) != (
        partition._layer_extra_key(csa_no_end, 3)
    )
    assert partition._layer_extra_key(csa_end, 3)[3] is True
    assert partition._layer_extra_key(csa_end, 2)[3] is False
    assert slice_geometry_layers(csa, 0, 3).sparse_attn is not None
    mid_a = slice_geometry_layers(csa, 0, 3).sparse_attn
    mid_b = slice_geometry_layers(csa, 1, 4).sparse_attn
    assert mid_a is not None
    assert mid_b is not None
    expected_mid_a = 2
    expected_mid_b = 1
    assert mid_a.ced_boundary == expected_mid_a
    assert mid_b.ced_boundary == expected_mid_b
    assert not mid_a.ced_handoff_at_end

    for start, end in ((-1, 2), (2, 6), (3, 2)):
        with pytest.raises(ValueError, match="Invalid layer slice"):
            slice_geometry_layers(csa, start, end)
    assert slice_geometry_layers(csa, 4, 4).mtp_layers == 0

    ple_geom = replace(
        csa, layer_types=("gqa", "ple", "gqa", "gqa"), ple_layer_ids=(3,), ple_dim=64
    )
    expected_ple_dim = 64
    assert slice_geometry_layers(ple_geom, 0, 2).ple_dim == expected_ple_dim

    assert balanced_pp_stage_ranges(0, 2) == ()
    assert balanced_pp_stage_ranges(-1, 2) == ()
    assert balanced_pp_stage_ranges(4, 0) == ((0, 4),)
    assert balanced_pp_stage_ranges(4, 1) == ((0, 4),)
    assert balanced_pp_stage_ranges(2, 5) == ((0, 1), (1, 2))


def test_geometry_allowlist_disabled_sparse_gate_and_scalar_guards() -> None:
    """Verify disabled MSA/QSA pass, output gate overrides/checks, and scalar guards."""
    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    for patch in (
        {"sparse_attention_config": {"use_sparse_attention": False}},
        {"indexer_budget": 0},
    ):
        cfg = copy.deepcopy(qwen_cfg)
        raw_text = cfg["text_config"]
        assert isinstance(raw_text, dict)
        raw_text.update(patch)
        assert rf.from_hf_config(cfg).sparse_attn is None

    for tok, prim in (("sparse_gqa", "MSA"), ("indexed_attention", "QSA")):
        cfg = copy.deepcopy(qwen_cfg)
        raw_text = cfg["text_config"]
        assert isinstance(raw_text, dict)
        raw_text["layer_types"] = [tok] * 60
        with pytest.raises(rf.UnsupportedArchitectureError, match=prim):
            rf.from_hf_config(cfg)

    for bad_flag in ("encoder_only", "is_encoder_decoder"):
        with pytest.raises(rf.UnsupportedArchitectureError, match=bad_flag):
            geometry_mod._validate_false_bool_flags(({bad_flag: True},), (bad_flag,))
        for non_bool in (0, 1, "true"):
            with pytest.raises(TypeError, match="boolean"):
                geometry_mod._parse_strict_bool(non_bool, bad_flag)

    assert (
        geometry_mod._resolve_attn_output_gate(
            {"attn_output_gate": False}, {"attn_output_gate": True}
        )
        is False
    )
    assert geometry_mod._resolve_attn_output_gate({"output_gate_type": "silu"}, {})
    assert not geometry_mod._resolve_attn_output_gate({"output_gate_type": "off"}, {})
    with pytest.raises(TypeError, match="boolean"):
        geometry_mod._resolve_attn_output_gate({"attn_output_gate": "false"}, {})
    with pytest.raises(TypeError, match="output_gate_type"):
        geometry_mod._resolve_attn_output_gate({"output_gate_type": 1}, {})
    for bad_gate in (
        {"attn_output_gate": False, "output_gate_type": "sigmoid"},
        {"output_gate_type": "0"},
        {"output_gate_type": "bogus"},
    ):
        with pytest.raises(ValueError, match="output_gate"):
            geometry_mod._resolve_attn_output_gate(bad_gate, {})

    for bad_reward in (-1, True, [1]):
        with pytest.raises(ValueError, match="num_reward_heads"):
            geometry_mod._validate_no_reward_heads({"num_reward_heads": bad_reward}, {})

    spec_kinds_only = ModelSpec(
        canonical_id="x",
        hf_repos=(),
        model_types=("x",),
        architectures=(),
        allowed_layer_kinds=frozenset({"csa2"}),
        allowed_primitives=frozenset(),
    )
    assert not geometry_mod._allows_csa2(spec_kinds_only)


def test_geometry_csa2_qsa_msa_and_ffn_parsers() -> None:
    """Verify CSA2, QSA, and MSA direct parsers and conflict guards."""
    csa_base: dict[str, object] = {
        "num_attention_heads": 64,
        "kv_source_layer_ids": [0, 2],
        "index_source_layer_ids": [1],
        "o_lora_rank": 128,
        "o_groups": 8,
        "use_sliding_window": False,
    }
    csa_spec = geometry_mod._resolve_csa2_sparse_spec(
        csa_base, 4, 512, 128, index_topk=256
    )
    assert csa_spec is not None
    assert csa_spec.swa_bytes_per_tok == 0.0

    for patch in (
        {"index_head_dim": 0},
        {"indexer_head_dim": 0},
        {"o_groups": 3},
        {"o_groups": 128},
        {"candidate_source_layer_id": 0},
    ):
        with pytest.raises(
            ValueError, match=r"index_head_dim|o_groups|candidate_source"
        ):
            geometry_mod._resolve_csa2_sparse_spec(
                {**csa_base, **patch}, 4, 512, 128, index_topk=256
            )

    qsa_spec = geometry_mod._resolve_qsa_sparse_spec(
        ({"indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_kv_heads": 1},),
        ("attention", "qwen_sparse_attention"),
        (0, 256, 128, 4, 2048),
    )
    assert qsa_spec is not None
    assert qsa_spec.kv_source_layer_ids == (0, 1)
    assert qsa_spec.fixed_state_page_bytes == pytest.approx(
        float(QSA_RAW_RING_TILE_ROWS * 1 * 128) * BF16_BYTES
    )
    assert (
        geometry_mod._resolve_qsa_sparse_spec(
            ({"indexer_budget": 2048},), ("full_attention",), (512, 128, 128, 2, 2048)
        )
        is None
    )
    assert (
        geometry_mod._resolve_qsa_sparse_spec(
            ({"indexer_budget": 2048},), ("linear_attention",), (0, 128, 128, 2, 2048)
        )
        is None
    )
    for budget, ratio in ((32, 64), (100, 64), (1, 3)):
        with pytest.raises(ValueError, match="indexer_budget"):
            geometry_mod._resolve_qsa_sparse_spec(
                ({"indexer_budget": budget, "indexer_compress_ratio": ratio},),
                ("full_attention",),
                (0, 128, 128, 2, budget),
            )

    msa_hybrid, _, _ = geometry_mod._resolve_msa_sparse_attn(
        {
            "layer_types": (
                "linear_attention",
                "linear_attention",
                "sparse_gqa",
                "sparse_gqa",
            ),
            "sparse_attention_config": _msa_sparse_cfg(),
        },
        4,
    )
    assert msa_hybrid is not None
    assert msa_hybrid.kv_source_layer_ids == (2, 3)
    msa_dis, _, _ = geometry_mod._resolve_msa_sparse_attn(
        {
            "sparse_attention_config": _msa_sparse_cfg(
                sparse_attention_freq=[0, 0, 1, 1],
                sparse_disable_index_value=[0, 0, 1, 1],
            )
        },
        4,
    )
    assert msa_dis is not None
    with pytest.raises(rf.UnsupportedArchitectureError, match="sparse_disable_index"):
        geometry_mod._resolve_msa_sparse_attn(
            {
                "sparse_attention_config": _msa_sparse_cfg(
                    sparse_attention_freq=[0, 0, 1, 1],
                    sparse_disable_index_value=[1, 1, 0, 1],
                )
            },
            4,
        )
    with pytest.raises(ValueError, match="conflicts"):
        geometry_mod._resolve_msa_sparse_attn(
            {
                "layer_types": ("linear_attention", "sparse_gqa"),
                "sparse_attention_config": _msa_sparse_cfg(
                    sparse_attention_freq=[1, 0]
                ),
            },
            2,
        )


def test_geometry_ffn_kinds_conflicts_and_compress_ratios() -> None:
    """Verify FFN kinds, routed experts, inter dims, multi-sparse, compress ratios."""
    assert (
        geometry_mod._resolve_ffn_kinds({"moe_layer_freq": [0, 1, 0, 1]}, {}, 4, 0)
        == ("dense",) * 4
    )
    assert geometry_mod._resolve_ffn_kinds(
        {"moe_layer_freq": [0, 1, 0, 1]}, {}, 4, 8
    ) == ("dense", "moe", "dense", "moe")
    with pytest.raises(ValueError, match="moe_layer_freq"):
        geometry_mod.config_has_routed_experts(
            {
                "num_experts": 16,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 4,
                "moe_layer_freq": ["false"] * 4,
            }
        )
    assert geometry_mod.config_has_routed_experts(
        {
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "mlp_layer_types": ["moe"] * 4,
            "moe_layer_freq": [0] * 4,
        }
    )
    assert not geometry_mod.config_has_routed_experts(
        {
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "mlp_layer_types": ["dense"] * 4,
            "moe_layer_freq": [1] * 4,
        }
    )
    assert not geometry_mod.config_has_routed_experts(
        {"num_experts": 16, "num_experts_per_tok": 2, "moe_layer_freq": [0] * 4}
    )

    expected_inter = (4096, 2048)
    assert (
        geometry_mod._resolve_dense_and_moe_inter(
            {"dense_intermediate_size": 4096, "intermediate_size": 2048}, 8
        )
        == expected_inter
    )
    expected_shared = 1024
    assert (
        geometry_mod._resolve_moe_dimensions(
            {
                "num_experts": 4,
                "num_experts_per_tok": 1,
                "intermediate_size": 512,
                "shared_intermediate_size": 1024,
            }
        )[4]
        == expected_shared
    )
    with pytest.raises(ValueError, match="Conflicting"):
        geometry_mod._resolve_dense_and_moe_inter(
            {"dense_intermediate_size": 4096, "intermediate_size": 2048}, -1
        )

    assert geometry_mod._resolve_compress_ratios(
        {"compress_ratios": [0.0, 2.0, 0.0]}, {}, 2, 1, allow_zero=True
    ) == (0.0, 2.0)
    for bad_ratios, mtp_len in (
        ([1.0, 2.0, -5.0], 1),
        ([float("nan"), 1.0], 0),
        ([float("inf"), 1.0], 0),
    ):
        with pytest.raises(ValueError, match="compress_ratios"):
            geometry_mod._resolve_compress_ratios(
                {"compress_ratios": bad_ratios}, {}, 2, mtp_len
            )
    with pytest.raises(ValueError, match="compress_ratios"):
        geometry_mod._resolve_compress_ratios(
            {"compress_ratios": [0.0, 1.0]}, {}, 2, 0, allow_zero=False
        )

    ident = rf.ModelIdentity(canonical_id="x", model_type="x", architectures=())
    for idx_override in ({"index_n_heads": 32}, {"index_head_dim": 64}):
        with pytest.raises(ValueError, match="Conflicting index"):
            geometry_mod._extract_geometry_for_identity(
                _synth_identity_cfg(
                    **idx_override,
                    sparse_attention_config=_msa_sparse_cfg(),
                ),
                ident,
            )
    with pytest.raises(ValueError, match="multiple sparse"):
        geometry_mod._extract_geometry_for_identity(
            _synth_identity_cfg(
                indexer_budget=2048,
                sparse_attention_config=_msa_sparse_cfg(),
            ),
            ident,
        )


def test_qsa_budget_shared_and_sparse_gqa_compress_ratios() -> None:
    """Verify QSA budget shares topk*block_size and MSA/QSA apply compress_ratios."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2, moe="ep", ep=2)
    qsa = _base_qsa_geometry()
    assert qsa.sparse_attn is not None
    qsa_blocks_only = replace(
        qsa,
        qsa_budget=0,
        sparse_attn=replace(qsa.sparse_attn, sparse_topk_blocks=16),
    )
    qsa_both_1024 = replace(
        qsa,
        qsa_budget=1024,
        sparse_attn=replace(qsa.sparse_attn, sparse_topk_blocks=16),
    )
    qsa_field_only = replace(
        qsa,
        qsa_budget=1024,
        sparse_attn=replace(qsa.sparse_attn, sparse_topk_blocks=0),
    )
    dec_shape = rf.StepShape(batch=2, rows_per_seq=1, context=4096)
    kv_1024 = _min_kv_bytes(qsa_both_1024, par, dec_shape, dtypes, "gqa")
    assert _min_kv_bytes(qsa_blocks_only, par, dec_shape, dtypes, "gqa") == (
        pytest.approx(kv_1024)
    )
    assert _min_kv_bytes(qsa_field_only, par, dec_shape, dtypes, "gqa") == (
        pytest.approx(kv_1024)
    )
    assert kv_1024 < _min_kv_bytes(qsa, par, dec_shape, dtypes, "gqa")

    msa = _base_msa_geometry()
    for base_g, ctx in ((msa, 4096), (qsa, 1024)):
        comp_g = replace(base_g, compress_ratios=(0.5,) * 4)
        sh = rf.StepShape(batch=2, context=ctx)
        lay = rf.SeqKvLayout(2, ctx, physical_kv_layout=False)
        step_delta = _min_kv_bytes(base_g, par, sh, dtypes, "gqa") - _min_kv_bytes(
            comp_g, par, sh, dtypes, "gqa"
        )
        mem_delta = (
            rf.hbm_breakdown_per_core_bytes(base_g, dtypes, par, lay).kv
            - rf.hbm_breakdown_per_core_bytes(comp_g, dtypes, par, lay).kv
        )
        assert step_delta > 0.0
        assert step_delta == pytest.approx(mem_delta)


def test_csa2_prefix_collectives_no_dup_merge_and_clamped_counts() -> None:
    """Verify CSA2 skips duplicate SWA DCP merge, keeps gather SWA, and clamps PP."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    csa = _base_csa2_geometry()
    prefill_hi = 131072
    hi_shape = rf.StepShape(
        batch=0,
        rows_per_seq=0,
        prefill_tokens=prefill_hi,
        prefix_hit_rate=1.0 - 1.0 / float(prefill_hi),
    )
    mla_hi = modules_by_name(csa, rf.Parallel(tp=4, kv_split=2), hi_shape, dtypes)[
        "mla"
    ]
    hi_counts = Counter(c.name for c in mla_hi.collectives if c.name.startswith("dcp_"))
    assert hi_counts == {"dcp_q_ag": 4, "dcp_lse_ag": 4, "dcp_out_rs": 4}
    swa_payload = 128.0 * float(_CSA2_HEAD_DIM) * BF16_BYTES
    mla_hi_pcp = modules_by_name(
        csa, rf.Parallel(tp=4, pcp=2, kv_split=2), hi_shape, dtypes
    )["mla"]
    assert Counter(
        c.name for c in mla_hi_pcp.collectives if c.name.startswith("dcp_")
    ) == {"dcp_q_ag": 4, "dcp_lse_ag": 4, "dcp_out_rs": 4}
    expected_swa_layers = csa.num_layers
    assert (
        sum(
            cnt
            for c, cnt in mla_hi_pcp.unique_collectives
            if c.name == "pcp_kv_ag" and c.payload == pytest.approx(swa_payload)
        )
        == expected_swa_layers
    )
    merge_with_small_swa = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=131072, prefix_hit_rate=0.999
    )
    mla_40 = modules_by_name(
        _csa2_40_geometry(),
        rf.Parallel(tp=4, kv_split=2),
        merge_with_small_swa,
        dtypes,
    )["mla"]
    assert Counter(c.name for c in mla_40.collectives if c.name.startswith("dcp_")) == {
        "dcp_q_ag": 40,
        "dcp_lse_ag": 40,
        "dcp_out_rs": 40,
    }

    gather_shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=16384, prefix_hit_rate=0.5
    )
    mla_pcp = modules_by_name(
        csa, rf.Parallel(tp=4, pcp=2, kv_split=2), gather_shape, dtypes
    )["mla"]
    assert any(
        c.name == "pcp_kv_ag" and c.payload == pytest.approx(swa_payload)
        for c in mla_pcp.collectives
    )

    assert csa.sparse_attn is not None
    hybrid_10 = replace(
        csa,
        num_layers=10,
        layer_types=("gqa",) * 7 + ("csa2",) * 3,
        ffn_kinds=("moe",) * 10,
        n_moe_layers=10,
        compress_ratios=(0.0,) * 10,
        sliding_window=0,
        sparse_attn=replace(
            csa.sparse_attn,
            kv_source_layer_ids=(7, 8, 9),
            index_source_layer_ids=(7, 8, 9),
        ),
    )
    mla_frac = modules_by_name(
        hybrid_10,
        rf.Parallel(tp=4, pp=3, pcp=2),
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=1024),
        dtypes,
    )["mla"]
    frac_counts = {
        (coll.name, round(coll.payload)): count
        for coll, count in mla_frac.unique_collectives
        if coll.name in ("out_ar", "pcp_kv_ag")
    }
    assert all(count <= 1 for count in frac_counts.values())
    assert sum(1 for (name, _) in frac_counts if name == "pcp_kv_ag") == len(
        ("latent", "index")
    )


def test_dsa_index_kv_bytes_parity_and_full_attention_resolution() -> None:
    """Verify CSA2 index KV parity, full_attention routing, and MSA edge paths."""
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    int4_dt = replace(fp8_dt, kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    par = rf.Parallel(tp=4)
    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None

    csa_no_topk = replace(csa, index_topk=0)
    assert kv_bytes_per_token_per_layer(
        csa_no_topk, fp8_dt, par, "csa2", physical=False
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(csa_no_topk, fp8_dt, par, "mla", physical=False)
    )

    csa_no_dim = replace(
        csa,
        index_head_dim=0,
        sparse_attn=replace(csa.sparse_attn, index_record_bytes=0.0),
    )
    for dt_case, phys in ((fp8_dt, True), (int4_dt, False)):
        assert kv_bytes_per_token_per_layer(
            csa_no_dim, dt_case, par, "csa2", physical=phys
        ) == pytest.approx(
            kv_bytes_per_token_per_layer(csa_no_dim, dt_case, par, "mla", physical=phys)
        )

    assert kv_bytes_per_token_per_layer(
        csa, fp8_dt, par, "full_attention", physical=False
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(csa, fp8_dt, par, "csa2", physical=False)
    )
    csa_rec0 = replace(
        csa, sparse_attn=replace(csa.sparse_attn, index_record_bytes=0.0)
    )
    assert kv_bytes_per_token_per_layer(
        csa_rec0, fp8_dt, par, "dsa", physical=True
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(csa_rec0, fp8_dt, par, "mla", physical=True)
        + float(_CSA2_INDEX_HD) * FP8_BYTES
        + SPARSE_MLA_SCALE_BYTES
    )

    msa = _base_msa_geometry()
    assert msa.sparse_attn is not None
    msa_no_idx_dim = replace(msa, index_head_dim=0)
    assert kv_bytes_per_token_per_layer(
        msa_no_idx_dim, fp8_dt, par, "sparse_gqa", physical=False
    ) == pytest.approx(float(2 * 1 * 128) * FP8_BYTES)
    msa_sharded = replace(
        msa, sparse_attn=replace(msa.sparse_attn, index_cache_sharded=True)
    )
    assert kv_bytes_per_token_per_layer(
        msa_sharded, fp8_dt, par, "gqa", physical=False
    ) == pytest.approx(float(2 * 1 * 128) * FP8_BYTES + float(128) * FP8_BYTES / 4.0)
    qsa = _base_qsa_geometry()
    assert kv_bytes_per_token_per_layer(
        qsa, fp8_dt, rf.Parallel(tp=2), "indexed_attention", physical=False
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(
            qsa, fp8_dt, rf.Parallel(tp=2), "gqa", physical=False
        )
    )


@pytest.mark.parametrize(
    ("num_kv_heads", "tp_deg", "kv_split", "expected_heads"),
    [
        (0, 4, 1, 0),
        (3, 2, 1, 2),
        (3, 4, 2, 2),
        (3, 8, 4, 2),
        (4, 3, 1, 2),
        (4, 8, 1, 1),
        (6, 8, 2, 2),
        (6, 8, 4, 3),
        (8, 3, 1, 3),
    ],
)
def test_kv_heads_on_rank_tp_span_uses_ceil(
    num_kv_heads: int,
    tp_deg: int,
    kv_split: int,
    expected_heads: int,
) -> None:
    """Verify TP-span kv_heads_on_rank rounds up without dropping KV heads."""
    geom = replace(_base_msa_geometry(), num_kv_heads=num_kv_heads)
    assert modules.kv_heads_on_rank(
        geom, rf.Parallel(tp=tp_deg, kv_split=kv_split)
    ) == (expected_heads)


@pytest.mark.parametrize("index_sources", [(0, 1, 2, 3), (0, 1)])
def test_tp_span_pcp_kv_ag_invariant_across_kv_split(
    index_sources: tuple[int, ...],
) -> None:
    """Verify dcp_span='tp' pcp_kv_ag payload does not inflate with kv_split."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    base_msa = _base_msa_geometry()
    assert base_msa.sparse_attn is not None
    geom = replace(
        base_msa,
        index_head_dim=128 if len(index_sources) < base_msa.num_layers else 0,
        sparse_attn=replace(base_msa.sparse_attn, index_source_layer_ids=index_sources),
    )
    shape = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=1024, prefix_hit_rate=0.5
    )
    payloads = [
        sum(
            c.payload
            for c in modules_by_name(
                geom, rf.Parallel(tp=8, pcp=2, kv_split=ks), shape, dtypes
            )["gqa"].collectives
            if c.name == "pcp_kv_ag"
        )
        for ks in (1, 2, 4, 8)
    ]
    assert payloads[0] > 0.0
    assert all(val == pytest.approx(payloads[0]) for val in payloads[1:])
    swa_geom = replace(
        base_msa,
        num_layers=2,
        layer_types=("sliding_attention", "sliding_attention"),
        ffn_kinds=("moe", "moe"),
        n_moe_layers=2,
        sliding_window=256,
        compress_ratios=(1.0, 1.0),
    )
    swa_payloads = [
        sum(
            c.payload
            for c in modules_by_name(
                swa_geom, rf.Parallel(tp=8, pcp=2, kv_split=ks), shape, dtypes
            )["swa"].collectives
            if c.name == "pcp_kv_ag"
        )
        for ks in (1, 2, 4, 8)
    ]
    assert swa_payloads[0] > 0.0
    assert all(val == pytest.approx(swa_payloads[0]) for val in swa_payloads[1:])


def test_csa2_no_topk_and_swa_only_and_mixed_dsa_rejection() -> None:
    """Verify CSA2 index_topk=0, swa_only_csa2, and mixed CSA2+DSA rejection."""
    bf16_dt = rf.Dtypes(
        w_dense=BF16_BYTES,
        w_dense_dtype="bfloat16",
        w_expert=BF16_BYTES,
        kv=BF16_BYTES,
        kv_dtype="bf16",
    )
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None

    csa_no_topk = replace(csa, index_topk=0)
    csa_empty_idx = replace(
        csa_no_topk, sparse_attn=replace(csa.sparse_attn, index_source_layer_ids=())
    )
    dec = rf.StepShape(batch=2, rows_per_seq=1, context=4096)
    assert modules_by_name(csa_no_topk, par, dec, fp8_dt)[
        "mla"
    ].fp8_flops == pytest.approx(
        modules_by_name(csa_empty_idx, par, dec, fp8_dt)["mla"].fp8_flops
    )

    swa_only = replace(csa, sparse_attn=replace(csa.sparse_attn, swa_only_csa2=True))
    swa_only_empty = replace(
        csa,
        sparse_attn=replace(
            csa.sparse_attn, swa_only_csa2=True, index_source_layer_ids=()
        ),
    )
    assert modules_by_name(swa_only, par, dec, bf16_dt)["mla"].fp8_flops == 0.0
    assert modules_by_name(swa_only, par, dec, bf16_dt)["mla"].strict_fp8_flops == 0.0
    assert memory.compute_w_attn(
        swa_only, fp8_dt, par, rf.count_layer_types(swa_only)
    ) == pytest.approx(
        memory.compute_w_attn(
            swa_only_empty, fp8_dt, par, rf.count_layer_types(swa_only_empty)
        )
    )
    assert memory.kv_bytes_per_core_parts(swa_only, fp8_dt, par, 1024) == pytest.approx(
        memory.kv_bytes_per_core_parts(swa_only_empty, fp8_dt, par, 1024)
    )
    mla_tok_b = kv_bytes_per_token_per_layer(swa_only, fp8_dt, par, "mla")
    assert kv_bytes_per_token_per_layer(swa_only, fp8_dt, par, "csa2") == pytest.approx(
        mla_tok_b
    )
    csa_no_idx = replace(
        csa, sparse_attn=replace(csa.sparse_attn, index_source_layer_ids=())
    )
    assert kv_bytes_per_token_per_layer(
        csa_no_idx, fp8_dt, par, "csa2"
    ) == pytest.approx(mla_tok_b)
    swa_only_fp8 = modules_by_name(swa_only, par, dec, fp8_dt)["mla"]
    swa_empty_fp8 = modules_by_name(swa_only_empty, par, dec, fp8_dt)["mla"]
    assert swa_only_fp8.hbm_bytes == pytest.approx(swa_empty_fp8.hbm_bytes)
    assert swa_only_fp8.fp8_flops == pytest.approx(swa_empty_fp8.fp8_flops)

    swa_zero = replace(swa_only, sliding_window=0)
    swa_zero_notopk = replace(swa_zero, index_topk=0)
    assert modules_by_name(swa_zero, par, dec, bf16_dt)[
        "mla"
    ].bf16_flops == pytest.approx(
        modules_by_name(swa_zero_notopk, par, dec, bf16_dt)["mla"].bf16_flops
    )
    pre_sw0 = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=8192, prefix_hit_rate=0.75
    )
    sw0_mod = modules_by_name(swa_zero, par, pre_sw0, bf16_dt)["mla"]
    sw0_ref = modules_by_name(swa_zero_notopk, par, pre_sw0, bf16_dt)["mla"]
    assert sw0_mod.fp8_flops == 0.0
    assert sw0_mod.bf16_flops == pytest.approx(sw0_ref.bf16_flops)
    assert sw0_mod.strict_hbm_bytes == pytest.approx(sw0_ref.strict_hbm_bytes)
    with pytest.raises(ValueError, match="at least one enabled"):
        geometry_mod._resolve_msa_layer_mask(
            {"layer_types": ["linear_attention"]}, {}, 1
        )
    with pytest.raises(ValueError, match="conflicts with explicit layer_types"):
        geometry_mod._resolve_msa_layer_mask(
            {"layer_types": ["linear_attention", "full_attention"]},
            {"sparse_attention_freq": [1, 1]},
            2,
        )
    with pytest.raises(ValueError, match="multiple sparse attention primitives"):
        geometry_mod._select_single_sparse_attn((csa.sparse_attn,), qsa_budget=2048)
    pre = rf.StepShape(
        batch=0, rows_per_seq=0, prefill_tokens=8192, prefix_hit_rate=0.75
    )
    hbm_by_topk = [
        modules_by_name(replace(swa_only, index_topk=topk), par, pre, fp8_dt)[
            "mla"
        ].strict_hbm_bytes
        for topk in (1024, 2048, 100000)
    ]
    assert all(val == pytest.approx(hbm_by_topk[0]) for val in hbm_by_topk[1:])

    mixed = replace(csa, layer_types=("csa2", "csa2", "dsa", "dsa"))
    with pytest.raises(ValueError, match="Mixed CSA2 and DSA"):
        modules.pass_costs(mixed, par, dec, fp8_dt)
    with pytest.raises(ValueError, match="Mixed CSA2 and DSA"):
        memory.compute_w_attn(mixed, fp8_dt, par, rf.count_layer_types(mixed))


def test_strict_vector_flops_uses_sharded_weights_and_unpack_gating() -> None:
    """Verify strict vector FLOPs use sharded indexer weights and unpack gating."""
    chip = rf.CHIPS["tpu7x"]
    native_fp4 = replace(chip, fp4_flops=chip.fp8_flops)
    msa = replace(_base_msa_geometry(), weight_block_size=(128, 128))
    csa = replace(_base_csa2_geometry(), weight_block_size=(128, 128))
    dt_bf16 = rf.Dtypes(w_dense=BF16_BYTES, w_dense_dtype="bfloat16", kv=FP8_BYTES)
    dt_fp8 = rf.Dtypes(w_dense=FP8_BYTES, w_dense_dtype="fp8", kv=FP8_BYTES)
    dt_fp4 = rf.Dtypes(w_dense=FP4_BYTES, w_dense_dtype="nvfp4", kv=FP8_BYTES)
    sh = rf.StepShape(batch=4, rows_per_seq=1, context=128)
    par8 = rf.Parallel(tp=8)
    assert msa.sparse_attn is not None
    assert csa.sparse_attn is not None
    msa_idx_diff = float(
        len(msa.sparse_attn.index_source_layer_ids)
        * msa.hidden
        * (msa.index_n_heads - max(1, msa.index_n_heads // 8))
        * msa.index_head_dim
    )
    csa_q_in = csa.q_lora_rank or csa.hidden
    csa_idx_diff = float(
        len(csa.sparse_attn.index_source_layer_ids)
        * (
            csa_q_in
            * (csa.index_n_heads - max(1, csa.index_n_heads // 8))
            * csa.index_head_dim
            + csa.hidden * (csa.index_n_heads - max(1, csa.index_n_heads // 8))
        )
    )
    for geom, mod_name, idx_diff in (
        (msa, "gqa", msa_idx_diff),
        (csa, "mla", csa_idx_diff),
    ):
        mod_fp8 = modules_by_name(geom, par8, sh, dt_fp8, chip=chip)[mod_name]
        assert mod_fp8.strict_vector_flops < mod_fp8.vector_flops
        mod_fp4 = modules_by_name(geom, par8, sh, dt_fp4, chip=chip)[mod_name]
        mod_bf16 = modules_by_name(geom, par8, sh, dt_bf16, chip=chip)[mod_name]
        expected_strict = (
            mod_bf16.strict_vector_flops
            + 0.5 * (mod_fp4.vector_flops - mod_bf16.vector_flops)
            - idx_diff
        )
        assert mod_fp4.strict_vector_flops == pytest.approx(expected_strict)

    msa_delta = 4.0 * (
        sparse_gqa_index_layer_weight_elems(msa, 8, strict=False)
        - sparse_gqa_index_layer_weight_elems(msa, 8, strict=True)
    )
    gqa_fp8 = modules_by_name(msa, par8, sh, dt_fp8, chip=chip)["gqa"]
    assert (gqa_fp8.vector_flops - gqa_fp8.strict_vector_flops) == pytest.approx(
        float(MATMUL_FLOP_PER_MAC * 4) * msa_delta / 128.0
    )

    dense_blk1 = replace(msa, weight_block_size=(1, 1), ffn_kinds=("dense",) * 4)
    dense_blk32 = replace(dense_blk1, weight_block_size=(1, 32))
    dt_nv_split = rf.Dtypes(
        w_dense=NVFP4_BYTES,
        w_dense_dtype="nvfp4",
        w_expert=NVFP4_BYTES,
        w_expert_dtype="nvfp4",
        w_ffn_dense=FP8_BYTES,
        w_ffn_dense_dtype="fp8",
        kv=FP8_BYTES,
    )
    assert modules_by_name(dense_blk32, par8, sh, dt_nv_split, chip=chip)[
        "gqa"
    ].vector_flops == pytest.approx(
        modules_by_name(dense_blk1, par8, sh, dt_nv_split, chip=chip)[
            "gqa"
        ].vector_flops
    )
    assert (
        modules_by_name(dense_blk32, par8, sh, dt_nv_split, chip=native_fp4)[
            "gqa"
        ].vector_flops
        > modules_by_name(dense_blk1, par8, sh, dt_nv_split, chip=native_fp4)[
            "gqa"
        ].vector_flops
    )
    for g1, g32, mname in (
        (dense_blk1, dense_blk32, "mlp"),
        (
            replace(msa, weight_block_size=(1, 1)),
            replace(msa, weight_block_size=(1, 32)),
            "moe",
        ),
    ):
        assert (
            modules_by_name(g32, par8, sh, dt_nv_split, chip=chip)[mname].vector_flops
            > modules_by_name(g1, par8, sh, dt_nv_split, chip=chip)[mname].vector_flops
        )
        dt_all_nv = replace(
            dt_nv_split, w_ffn_dense=NVFP4_BYTES, w_ffn_dense_dtype="nvfp4"
        )
        assert modules_by_name(g32, par8, sh, dt_all_nv, chip=chip)[
            mname
        ].vector_flops == pytest.approx(
            modules_by_name(g1, par8, sh, dt_all_nv, chip=chip)[mname].vector_flops
        )


def test_csa2_weight_edges_and_latent_kv_alignment_monotonic() -> None:
    """Verify CSA2 weight edge dims, align=0 guard, and monotonic packed KV."""
    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None
    csa_no_lora = replace(
        csa,
        q_lora_rank=0,
        sparse_attn=replace(csa.sparse_attn, o_lora_rank=0),
    )
    assert csa2_layer_weight_elems(replace(csa_no_lora, num_heads=0), 4) == (
        pytest.approx(float(_CSA2_HIDDEN * _CSA2_HEAD_DIM))
    )
    assert csa2_layer_weight_elems(replace(csa_no_lora, v_head_dim=0), 4) == (
        pytest.approx(
            float(
                _CSA2_HIDDEN * 16 * _CSA2_HEAD_DIM
                + _CSA2_HIDDEN * _CSA2_HEAD_DIM
                + 16 * _CSA2_HEAD_DIM * _CSA2_HIDDEN
            )
        )
    )
    assert csa2_layer_weight_elems(csa_no_lora, 4) == pytest.approx(
        float(
            _CSA2_HIDDEN * 16 * _CSA2_HEAD_DIM
            + _CSA2_HIDDEN * _CSA2_HEAD_DIM
            + 16 * 128 * _CSA2_HIDDEN
        )
    )
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par_dcp = rf.Parallel(tp=4, kv_split=2)
    dec_sh = rf.StepShape(batch=2, rows_per_seq=1, context=128)
    out_rs_128 = next(
        c
        for c in modules_by_name(csa, par_dcp, dec_sh, fp8_dt)["mla"].collectives
        if c.name == "dcp_out_rs"
    )
    out_rs_0 = next(
        c
        for c in modules_by_name(replace(csa, v_head_dim=0), par_dcp, dec_sh, fp8_dt)[
            "mla"
        ].collectives
        if c.name == "dcp_out_rs"
    )
    assert out_rs_0.payload == pytest.approx(4.0 * out_rs_128.payload)

    for kv_w, expected in ((1.0, 576.0), (2.0, 1024.0)):
        dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=kv_w)
        assert modules._mla_latent_kv_bytes(csa, dt, 0, physical=True) == pytest.approx(
            expected
        )
    mla_csa = replace(csa, kv_lora_rank=512)
    assert modules._mla_latent_kv_bytes(mla_csa, fp8_dt, 0, physical=True) == (
        pytest.approx(576.0)
    )
    phys_vals = [
        modules._mla_latent_kv_bytes(
            csa,
            rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=kv_w),
            128,
            physical=True,
        )
        for kv_w in (0.5, 1.0, 1.5, 1.9, 1.99, 2.0, 4.0)
    ]
    assert all(left <= right for left, right in pairwise(phys_vals))


def test_indexer_kv_heads_qsa_block_divisor_and_scan_cap_flops() -> None:
    """Verify indexer_kv_heads, QSA block divisor, DCP/TP, and scan_cap FLOPs."""
    bf16_dt = rf.Dtypes(
        w_dense=BF16_BYTES,
        w_dense_dtype="bfloat16",
        w_expert=BF16_BYTES,
        kv=BF16_BYTES,
        kv_dtype="bf16",
    )
    qsa = _base_qsa_geometry()
    assert qsa.sparse_attn is not None
    qsa_4kh = replace(qsa, sparse_attn=replace(qsa.sparse_attn, indexer_kv_heads=4))
    assert (
        sparse_gqa_index_layer_weight_elems(qsa_4kh, 2)
        - sparse_gqa_index_layer_weight_elems(qsa, 2)
    ) == pytest.approx(float(3 * qsa.hidden * qsa.index_head_dim))

    qsa_b128 = replace(
        qsa,
        sparse_attn=replace(
            qsa.sparse_attn, sparse_block_size=128, sparse_topk_blocks=16
        ),
    )
    par_k1 = rf.Parallel(tp=2, kv_split=1)
    for sh in (
        rf.StepShape(batch=4, rows_per_seq=1, context=8192),
        rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=8192),
    ):
        f64 = modules_by_name(qsa, par_k1, sh, bf16_dt)["gqa"]
        f128 = modules_by_name(qsa_b128, par_k1, sh, bf16_dt)["gqa"]
        assert f64.fp8_flops == pytest.approx(2.0 * f128.fp8_flops)
        assert f64.fp8_flops == pytest.approx(2.0 * f64.strict_fp8_flops)

    qsa_k2 = modules_by_name(
        replace(qsa, sparse_attn=replace(qsa.sparse_attn, dcp_span="tp")),
        rf.Parallel(tp=2, kv_split=2),
        rf.StepShape(batch=4, rows_per_seq=1, context=8192),
        bf16_dt,
    )["gqa"]
    qsa_k1 = modules_by_name(
        qsa, par_k1, rf.StepShape(batch=4, rows_per_seq=1, context=8192), bf16_dt
    )["gqa"]
    assert qsa_k1.fp8_flops == pytest.approx(2.0 * qsa_k2.fp8_flops)

    msa = _base_msa_geometry()
    assert msa.sparse_attn is not None
    msa_cap = replace(
        msa, sparse_attn=replace(msa.sparse_attn, candidate_scan_cap=4096)
    )
    sh_16k = rf.StepShape(batch=2, rows_per_seq=1, context=16384)
    assert (
        modules_by_name(msa_cap, par_k1, sh_16k, bf16_dt)["gqa"].fp8_flops
        < modules_by_name(msa, par_k1, sh_16k, bf16_dt)["gqa"].fp8_flops
    )
    assert _min_kv_bytes(msa_cap, par_k1, sh_16k, bf16_dt, "gqa") < _min_kv_bytes(
        msa, par_k1, sh_16k, bf16_dt, "gqa"
    )

    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None
    csa_nocap = replace(csa, sparse_attn=replace(csa.sparse_attn, candidate_scan_cap=0))
    for sh in (
        sh_16k,
        rf.StepShape(
            batch=0, rows_per_seq=0, prefill_tokens=16384, prefix_hit_rate=0.5
        ),
    ):
        mc = modules_by_name(csa, rf.Parallel(tp=4), sh, bf16_dt)["mla"]
        mn = modules_by_name(csa_nocap, rf.Parallel(tp=4), sh, bf16_dt)["mla"]
        assert mc.fp8_flops < mn.fp8_flops
        assert mc.strict_fp8_flops < mn.strict_fp8_flops


def test_dual_hc_pass_costs_and_lm_head_dtype_routing() -> None:
    """Verify dual-HC hc_proj HBM/FLOPs, mixer gating, and lm_head bucket routing."""
    chip = rf.CHIPS["tpu7x"]
    native_chip = replace(chip, int8_flops=chip.fp8_flops, fp4_flops=chip.fp8_flops)
    geom = replace(
        _base_msa_geometry(),
        hidden=1024,
        num_layers=4,
        layer_types=("gqa",) * 4,
        num_heads=8,
        num_kv_heads=2,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        ffn_kinds=("dense",) * 4,
        n_moe_layers=0,
        n_dense_layers=4,
        sparse_attn=None,
        hc_mult=4,
        hc_lowrank=32,
    )
    tp = 2
    per_layer = 2 * 2 * 1024 * 32 * 4 + 2 * (4**2) * 1024
    mixer = 2 * 1024 * 32 * 4
    dt_bf16 = rf.Dtypes(w_dense=BF16_BYTES, lm_head=BF16_BYTES, kv=BF16_BYTES)
    sh = rf.StepShape(batch=4, rows_per_seq=1, context=64)
    hc_on = modules_by_name(geom, rf.Parallel(tp=tp), sh, dt_bf16)["hc_proj"]
    hc_off = modules_by_name(
        geom, rf.Parallel(tp=tp), sh, dt_bf16, include_lm_head=False
    )["hc_proj"]
    assert hc_on.hbm_bytes == pytest.approx(
        float(4 * per_layer + mixer) * BF16_BYTES / float(tp)
    )
    assert hc_on.bf16_flops == pytest.approx(
        float(MATMUL_FLOP_PER_MAC * 4 * (4 * per_layer + mixer)) / float(tp)
    )
    assert (hc_on.hbm_bytes - hc_off.hbm_bytes) == pytest.approx(
        float(mixer) * BF16_BYTES / float(tp)
    )
    assert (hc_on.bf16_flops - hc_off.bf16_flops) == pytest.approx(
        float(MATMUL_FLOP_PER_MAC * 4 * mixer) / float(tp)
    )

    cases = (
        (
            rf.Dtypes(
                w_dense=INT8_BYTES,
                w_dense_dtype="int8",
                lm_head=INT8_BYTES,
                tied_to_dense=("lm_head",),
            ),
            native_chip,
            "int8_flops",
        ),
        (
            rf.Dtypes(
                w_dense=NVFP4_BYTES,
                w_dense_dtype="nvfp4",
                lm_head=NVFP4_BYTES,
                tied_to_dense=("lm_head",),
            ),
            native_chip,
            "fp4_flops",
        ),
        (
            rf.Dtypes(lm_head=INT8_BYTES, lm_head_dtype="int8"),
            native_chip,
            "int8_flops",
        ),
        (rf.Dtypes(lm_head=FP8_BYTES, lm_head_dtype="fp8"), chip, "fp8_flops"),
        (rf.Dtypes(lm_head=BF16_BYTES), chip, "bf16_flops"),
    )
    for dt_case, chip_case, bucket_attr in cases:
        lm_mod = modules_by_name(geom, rf.Parallel(tp=tp), sh, dt_case, chip=chip_case)[
            "lm_head"
        ]
        assert getattr(lm_mod, bucket_attr) > 0.0
        for other in ("fp8_flops", "bf16_flops", "fp4_flops", "int8_flops"):
            if other != bucket_attr:
                assert getattr(lm_mod, other) == 0.0


def test_partition_mtp_conservation_hc_mixer_and_ced_signature() -> None:
    """Verify PP prefix MTP delta, HC mixer placement, stage flags, and CED key."""
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    par_pp2 = rf.Parallel(tp=2, pp=2, moe="ep", ep=2)
    dense_tail_none = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        ffn_kinds=("dense", "dense", "dense", "none"),
        n_moe_layers=0,
        n_dense_layers=3,
        mtp_layers=1,
    )
    msa_base = _base_msa_geometry()
    assert msa_base.sparse_attn is not None
    msa_mtp = replace(
        msa_base,
        mtp_layers=1,
        sparse_attn=replace(msa_base.sparse_attn, index_source_layer_ids=(0, 1)),
    )
    for geom in (dense_tail_none, msa_mtp):
        full = rf.hbm_breakdown_per_core_bytes(
            geom,
            dtypes,
            replace(par_pp2, pp=1),
            rf.SeqKvLayout(2, 1024, include_mtp_kv=True),
        )
        stages = partition.pp_stage_per_stage_breakdowns(
            geom,
            dtypes,
            par_pp2,
            (1024, 2),
            (2, 2),
            options=partition.PpStageOptions(include_mtp_kv=True),
        )
        emb, lm = memory._compute_w_head(geom, dtypes, par_pp2.tp)
        assert sum(s.weights for s in stages) == pytest.approx(full.weights)
        assert sum(s.kv for s in stages) == pytest.approx(full.kv)
        assert stages[0].weights >= emb
        assert stages[1].weights >= lm

    lin_on, _ = partition.pp_stage_kv_parts(
        dense_tail_none, dtypes, par_pp2, ((2, 2), 1024), include_mtp_kv=True
    )
    lin_off, _ = partition.pp_stage_kv_parts(
        dense_tail_none, dtypes, par_pp2, ((2, 2), 1024), include_mtp_kv=False
    )
    assert lin_on > lin_off

    hc_geom = replace(
        dense_tail_none,
        ffn_kinds=("dense",) * 4,
        n_dense_layers=4,
        mtp_layers=0,
        hc_mult=4,
        hc_lowrank=32,
    )
    hc_stages = partition.pp_stage_per_stage_breakdowns(
        hc_geom, dtypes, par_pp2, (64, 1), (2, 2)
    )
    no_hc_stages = partition.pp_stage_per_stage_breakdowns(
        replace(hc_geom, hc_mult=1, hc_lowrank=0), dtypes, par_pp2, (64, 1), (2, 2)
    )
    mixer_b = memory._compute_w_hc_mixer(hc_geom, dtypes, par_pp2.tp)
    assert (hc_stages[1].weights - hc_stages[0].weights) - (
        no_hc_stages[1].weights - no_hc_stages[0].weights
    ) == pytest.approx(mixer_b)

    sf_sum = partition.scale_pp_stage_floor(
        hc_geom,
        rf.CHIPS["tpu7x"],
        par_pp2,
        (rf.StepShape(batch=2, context=64), rf.FloorOptions(dtypes=dtypes)),
        (2, 2),
        reduce="sum",
    )
    name_counts = Counter(m.name for m in sf_sum.modules)
    assert name_counts["embed"] == 1
    assert name_counts["lm_head"] == 1
    full_hc = modules_by_name(
        hc_geom, replace(par_pp2, pp=1), rf.StepShape(batch=2, context=64), dtypes
    )["hc_proj"]
    assert sum(m.hbm_bytes for m in sf_sum.modules if m.name == "hc_proj") == (
        pytest.approx(full_hc.hbm_bytes)
    )

    csa = _base_csa2_geometry()
    assert csa.sparse_attn is not None
    csa_8 = replace(
        csa,
        num_layers=8,
        layer_types=("csa2",) * 8,
        ffn_kinds=("moe",) * 8,
        n_moe_layers=8,
        compress_ratios=(0.0,) * 8,
        sparse_attn=replace(
            csa.sparse_attn,
            kv_source_layer_ids=tuple(range(8)),
            index_source_layer_ids=tuple(range(8)),
            ced_boundary=6,
        ),
    )
    assert partition._stage_layer_signature(csa_8, 2, 4) != (
        partition._stage_layer_signature(csa_8, 4, 6)
    )


def test_spec_draft_dcp_clamp_unpadded_flags_and_valid_kv_splits() -> None:
    """Verify draft DCP clamping, unpadded draft flags, and valid_kv_splits_for_tp."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    msa = _base_msa_geometry()
    opts = rf.FloorOptions(dtypes=dtypes)
    spec_k1 = rf.SpecShape(batch=2, context=1024, spec_k=1)
    draft_msa = replace(msa, sparse_attn=None)
    mods_ks2 = step.build_spec_draft_modules(
        msa, chip, rf.Parallel(tp=8, ep=8, moe="ep", kv_split=2), spec_k1, opts
    )
    mods_ks1 = step.build_spec_draft_modules(
        msa, chip, rf.Parallel(tp=8, ep=8, moe="ep", kv_split=1), spec_k1, opts
    )
    assert mods_ks2 != mods_ks1
    expected_draft_kv_split = 2
    for kv_split in (4, 8):
        par = rf.Parallel(tp=8, ep=8, moe="ep", kv_split=kv_split)
        assert (
            modules.draft_parallel_for_geometry(draft_msa, par).kv_split
            == expected_draft_kv_split
        )
        assert step.build_spec_draft_modules(msa, chip, par, spec_k1, opts) == mods_ks2
        assert step.spec_cycle_floor(msa, chip, par, spec_k1, opts).hard_floor_s > 0.0
        assert (
            step.unpadded_strict_resource_buckets(
                msa,
                chip,
                par,
                rf.StepShape(batch=2, rows_per_seq=2, context=1024),
                step.UnpaddedFloorOptions(dtypes=dtypes, spec_k=1),
            )[0]
            > 0.0
        )
        assert (
            partition.scale_pp_stage_floor(
                msa,
                chip,
                replace(par, pp=2),
                (rf.StepShape(batch=2, context=1024), opts),
                (2, 2),
                spec_k=1,
            ).hard_floor_s
            > 0.0
        )

    par_tp4 = rf.Parallel(tp=4, ep=4, moe="ep")
    sh = rf.StepShape(batch=2, rows_per_seq=3, context=128)
    unpad_off = step.UnpaddedFloorOptions(
        dtypes=dtypes,
        spec_k=2,
        include_embed=False,
        include_lm_head=False,
        zero_weights=True,
    )
    mods_off, zero_off, _, _ = step._eval_unpadded_modules(
        msa, chip, par_tp4, sh, unpad_off
    )
    mod_names = {m.name for m in mods_off}
    assert "embed" not in mod_names
    assert "lm_head" not in mod_names
    assert "draft_embed" in mod_names
    assert "draft_lm_head" in mod_names
    assert "embed" not in zero_off
    assert "lm_head" not in zero_off
    assert "draft_embed" in zero_off
    assert "draft_lm_head" in zero_off
    b_on = step.unpadded_strict_resource_buckets(
        msa, chip, par_tp4, sh, step.UnpaddedFloorOptions(dtypes=dtypes)
    )
    b_off = step.unpadded_strict_resource_buckets(
        msa,
        chip,
        par_tp4,
        sh,
        step.UnpaddedFloorOptions(
            dtypes=dtypes, include_embed=False, include_lm_head=False
        ),
    )
    assert b_off[0] < b_on[0]

    for geom in (msa, _base_qsa_geometry(), _base_csa2_geometry()):
        assert step._draft_geom_for_spec(geom).sparse_attn is None
        assert (
            step.spec_cycle_floor(
                geom, chip, par_tp4, rf.SpecShape(batch=2, context=128, spec_k=1), opts
            ).hard_floor_s
            > 0.0
        )

    assert msa.sparse_attn is not None
    msa_grp = replace(
        msa, sparse_attn=replace(msa.sparse_attn, dcp_span="kv_head_group")
    )
    csa_packed = replace(_base_csa2_geometry(), num_kv_heads=0, kv_lora_rank=0)
    assert solver.valid_kv_splits_for_tp(msa, 8) == (1, 2, 4, 8)
    assert solver.valid_kv_splits_for_tp(msa_grp, 8) == (1, 2)
    assert solver.valid_kv_splits_for_tp(_base_qsa_geometry(), 8) == (1, 2, 4)
    assert solver.valid_kv_splits_for_tp(csa_packed, 8) == (1, 2, 4, 8)
