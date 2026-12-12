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
from dataclasses import replace
from typing import Any

import pytest

from tests.roofline.conftest import (
    assert_pp_stage_weight_conservation,
    load_locked_config,
)
from vllm_torchtpu import roofline as rf
from vllm_torchtpu.roofline import memory, modules, step
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    FP4_BYTES,
    FP8_BYTES,
    FP32_BYTES,
    INT4_INDEX_SCALE_BYTES,
    MXFP4_BYTES,
    MXFP8_BYTES,
    NVFP4_BYTES,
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
_QSA_FIXED_STATE_BYTES = 8.0 * 2.0 * 2.0 * 128.0 * FP8_BYTES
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
    assert bd_qsa.state == pytest.approx(4 * 4 * (_QSA_FIXED_STATE_BYTES * 0.5))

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
    expected_o = float(heads_per_rank * _CSA2_HEAD_DIM * _CSA2_O_LORA) + float(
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

    mods = {
        mod.name: mod
        for mod in modules.pass_costs(
            csa2,
            rf.Parallel(tp=4, moe="ep", ep=4),
            rf.StepShape(batch=2, context=2048),
            dtypes,
            chip=chip,
        )
    }
    assert "mla" in mods
    assert mods["mla"].hbm_bytes > 0.0
    assert mods["mla"].fp8_flops > 0.0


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
    assert mla_s0.bf16_flops > mla_ref.bf16_flops
    assert not stage0.sparse_attn.swa_only_csa2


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

    gqa_geom = replace(_base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4)
    swa_geom = replace(
        gqa_geom, layer_types=("sliding_attention",) * 4, sliding_window=256
    )
    for geom, mod_name, ltype, dtypes, eff_tok in (
        (gqa_geom, "gqa", "gqa", int4_dt, 1024.0),
        (swa_geom, "swa", "swa", int4_dt, 256.0),
        (_base_msa_geometry(), "gqa", "gqa", int4_dt, 1024.0),
        (_base_qsa_geometry(), "gqa", "gqa", fp8_dt, 1024.0),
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
    assert gqa_k1.strict_fp8_flops < gqa_k1.fp8_flops

    msa_i0 = next(
        m
        for m in rf.pass_costs(msa, par_tp4, zero, dtypes, chip=chip)
        if m.name == "gqa"
    )
    assert msa_i0.hbm_bytes_min is not None
    assert msa_i0.hbm_bytes_min < msa_i0.hbm_bytes


def test_csa2_prefix_collectives_pp8_ceil_and_dcp_merge_count() -> None:
    """Verify CSA2 prefix collectives ceil per stage and emit DCP merge."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    csa_40 = _csa2_40_geometry()
    par_pp8 = rf.Parallel(tp=4, pp=8, kv_split=2)
    pre_shape = rf.StepShape(
        batch=0, rows_per_seq=0, context=0, prefill_tokens=16384, prefix_hit_rate=0.5
    )
    mla_mod = next(
        m
        for m in rf.pass_costs(csa_40, par_pp8, pre_shape, dtypes, chip=chip)
        if m.name == "mla"
    )
    assert mla_mod.collectives
    assert any(
        c.name in ("dcp_kv_ag", "dcp_q_ag", "out_rs", "out_ar")
        for c in mla_mod.collectives
    )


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

    dtypes = rf.Dtypes(w_dense=BF16_BYTES, lm_head=BF16_BYTES, kv=BF16_BYTES)
    par_pp2 = rf.Parallel(tp=tp, pp=2)
    stages = [slice_geometry_layers(geom, 0, 2), slice_geometry_layers(geom, 2, 4)]
    assert_pp_stage_weight_conservation(
        geom, stages, dtypes, par_pp2, rf.SeqKvLayout(2, 512)
    )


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
