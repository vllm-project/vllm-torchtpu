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
"""Compacted unit tests for companion draft (DSpark/DFlash/MTP) roofline modeling."""

from __future__ import annotations

import base64
import copy
import hashlib
import itertools
import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from tests.roofline import test_model_lockin
from tests.roofline.conftest import (
    FIXTURES_DIR,
    load_locked_bundle,
    load_locked_config,
    make_scenario,
)
from vllm_torchtpu import roofline as rf
from vllm_torchtpu.roofline import (
    cli,
    hf_loader,
    memory,
    modules,
    occupancy,
    schema,
)
from vllm_torchtpu.roofline import constants as rf_constants
from vllm_torchtpu.roofline import geometry as rf_geometry
from vllm_torchtpu.roofline.collectives import eval_link_subset_bound_s
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    CSA2_INDEX_RECORD_BYTES,
    FP4_BYTES,
    FP8_BYTES,
    MXFP4_BYTES,
    MXFP8_BYTES,
)
from vllm_torchtpu.roofline.crossover import (
    _build_solve_context_for_crossover,
    _KvLookupOptions,
    _KvPartsLookup,
    _SweepKvRequest,
)
from vllm_torchtpu.roofline.geometry import (
    DraftSpec,
    HostTableResidency,
    HostTableSpec,
    ModelIdentity,
    SparseAttnSpec,
    _extract_geometry_for_identity,
    draft_layer_geometry,
    slice_geometry_layers,
)
from vllm_torchtpu.roofline.modules import (
    kv_bytes_per_token_per_layer,
    resolve_mtp_dtypes,
)
from vllm_torchtpu.roofline.partition import (
    balanced_pp_partition,
    pp_stage_memory_parts,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.solver import (
    _decode_capacity_profile,
    _DisaggDecodeState,
    _DisaggRatioTarget,
    _eval_decode_offload_timing,
    _offload_pcie_read_s,
    _PrefillOption,
    _SolveContext,
    _stage_steady_state_cap,
)
from vllm_torchtpu.roofline.step import (
    UnpaddedFloorOptions,
    _eval_unpadded_modules,
    build_spec_draft_modules,
    unpadded_strict_resource_buckets_with_pcie,
)
from vllm_torchtpu.roofline.step import _draft_fc_module as draft_fc_module
from vllm_torchtpu.roofline.step import _draft_markov_module as draft_markov_module

_UNIT_BYTE_TOL = 1e-6
_CLI_USAGE_EXIT = 2
_SWA_TP = 8
_SWA_CONCURRENCY = 64
_HIT_DIFF_TOL = 1e-4
_CSA2_SWA_BYTES = 1024.0
_QSA_COMP_K_BYTES = 128.0
_QSA_FIXED_STATE_BYTES = 524_288.0
_MARKOV_RANK = 256
_MARKOV_SPEC_K = 7
_DRAFT_SWA_WINDOW = 1024
_RED_CSA2_LAYERS = 40
_RED_CSA2_SW = 128
_RED_CSA2_KV_SOURCES = (9, 19, 29, 39)
_RED_CSA2_IDX_SOURCES = (4, 9, 14, 19, 24, 29, 34, 39)
_RED_DRAFT_DENSE_INTER = 8192
_RED_DRAFT_HEADS = 32
_RED_DRAFT_KV_HEADS = 2
_RED_DRAFT_HEAD_DIM = 64

_MINIMAX_DRAFT_HIDDEN = 6144
_MINIMAX_DRAFT_HEADS = 64
_MINIMAX_DRAFT_KV_HEADS = 4
_MINIMAX_DRAFT_HEAD_DIM = 128
_MINIMAX_DRAFT_LAYERS = 5
_MINIMAX_TARGET_LAYERS = 60
_MINIMAX_DRAFT_FFN_HIDDEN = 12288
_MINIMAX_DRAFT_EXPERTS = 128
_MINIMAX_DRAFT_TOPK = 4
_MINIMAX_DRAFT_SWA = 4096
_MINIMAX_DRAFT_VOCAB = 200064
_MINIMAX_DRAFT_MAX_POS = 1048576
_MINIMAX_MASK_TOKEN_ID = 200058
_MINIMAX_INTERMEDIATE = 3072
_MINIMAX_TARGET_LAYER_IDS = [3, 17, 31, 45, 59]

_W2_DS_KV_SOURCES = (2, 8, 14, 20)
_W2_DS_IDX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
_W2_DS_DEC_CTX = 4096
_W2_DS_BATCH = 64
_W2_DS_SPEC_K = 3
_W2_DS_DRAFT_LAYERS = 3
_W2_DS_DRAFT_EXPERTS = 128
_W2_DS_DRAFT_TOPK = 3
_W2_DS_DRAFT_BLOCK = 5
_W2_DS_DRAFT_FC_MULT = 3
_W2_DS_BOUND_REL_TOL = 1e-9
_W2_DS_BOUND_ABS_TOL = 1e-12
_W2_OFFLOAD_BUDGET_B = 1e9
_W2_CONSTRAINED_HBM_SLACK_B = 2e6
_W2_CONSTRAINED_OFFLOAD_B = 1e6
_W2_MINIMAX_LAYERS = 8
_W2_MINIMAX_CTX = 8192
_W2_MINIMAX_SWA = 4096
_W2_MINIMAX_DRAFT_LAYERS = 2
_W2_MINIMAX_DRAFT_INTER = 2048
_W2_MINIMAX_BATCH = 16
_W2_PP2 = 2
_W2_PP4 = 4
_W2_ODD_LAYERS = 39
_W2_TWO = 2.0
_W2_HEAVY_TABLE_SCALE = 1000.0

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
    """Build a compact CSA2 geometry with o_lora_rank and SWA."""
    sparse = SparseAttnSpec(
        kind="csa2",
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 2, 3),
        candidate_scan_cap=16384,
        index_record_bytes=CSA2_INDEX_RECORD_BYTES,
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


def _qsa_only_geometry() -> rf.ModelGeometry:
    """Build a 2-layer indexed-attention-only QSA geometry."""
    sparse = SparseAttnSpec(
        kind="qsa",
        kv_source_layer_ids=(0, 1),
        index_source_layer_ids=(0, 1),
        compressed_key_bytes_per_tok=_QSA_COMP_K_BYTES,
        fixed_state_page_bytes=_QSA_FIXED_STATE_BYTES,
    )
    return rf.ModelGeometry(
        hidden=1024,
        num_layers=2,
        layer_types=("indexed_attention",) * 2,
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


def _solve_ctx_for_test(
    geom: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    scen: rf.TrafficScenario,
) -> _SolveContext:
    """Construct a compact _SolveContext for solver helper unit checks."""
    return _build_solve_context_for_crossover((geom, dtypes, chip), scen, (), {})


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


def _expected_dense_dspark_spec() -> DraftSpec:
    """Return expected DraftSpec matching _dense_dspark_draft_config."""
    return DraftSpec(
        kind="dspark",
        num_layers=5,
        layer_kind="sliding_attention",
        dense_inter=4096,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=3,
        markov_rank=128,
        attn_output_gate=False,
    )


def _minimax_shaped_dspark_draft_config() -> dict[str, object]:
    """Build a complete MiniMax-shaped DSpark companion draft HF config."""
    dspark_sub: dict[str, object] = {
        "markov_rank": _MARKOV_RANK,
        "markov_head_type": "vanilla",
        "mask_token_id": _MINIMAX_MASK_TOKEN_ID,
        "hybrid_context_fusion": False,
        "aux_gemm_precision": "bf16",
        "use_dense_ffn": True,
        "ffn_hidden_size": _MINIMAX_DRAFT_FFN_HIDDEN,
    }
    dflash_sub: dict[str, object] = {
        "num_hidden_layers": _MINIMAX_DRAFT_LAYERS,
        "num_target_layers": _MINIMAX_TARGET_LAYERS,
        "context_source": "target_layers",
        "block_size": _MARKOV_SPEC_K,
        "mask_token_id": _MINIMAX_MASK_TOKEN_ID,
        "target_layer_ids": list(_MINIMAX_TARGET_LAYER_IDS),
        "layer_types": ["sliding_attention"] * _MINIMAX_DRAFT_LAYERS,
        "sliding_window": _MINIMAX_DRAFT_SWA,
    }
    common_boilers: dict[str, object] = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "output_hidden_states": False,
        "return_dict": True,
        "dtype": "bfloat16",
        "chunk_size_feed_forward": 0,
        "is_encoder_decoder": False,
        "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
        "label2id": {"LABEL_0": 0, "LABEL_1": 1},
        "problem_type": None,
        "tie_word_embeddings": False,
        "output_attentions": False,
    }
    text_cfg: dict[str, object] = {
        **copy.deepcopy(common_boilers),
        "_name_or_path": "",
        "hidden_size": _MINIMAX_DRAFT_HIDDEN,
        "intermediate_size": _MINIMAX_INTERMEDIATE,
        "num_hidden_layers": _MINIMAX_DRAFT_LAYERS,
        "num_attention_heads": _MINIMAX_DRAFT_HEADS,
        "num_key_value_heads": _MINIMAX_DRAFT_KV_HEADS,
        "head_dim": _MINIMAX_DRAFT_HEAD_DIM,
        "vocab_size": _MINIMAX_DRAFT_VOCAB,
        "max_position_embeddings": _MINIMAX_DRAFT_MAX_POS,
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": True,
        "attention_output_gate": False,
        "rope_theta": 10000000,
        "rotary_dim": 64,
        "partial_rotary_factor": 0.5,
        "hidden_act": "swigluoai",
        "use_qk_norm": True,
        "dense_intermediate_size": _MINIMAX_DRAFT_FFN_HIDDEN,
        "shared_intermediate_size": _MINIMAX_INTERMEDIATE,
        "num_local_experts": _MINIMAX_DRAFT_EXPERTS,
        "num_experts_per_tok": _MINIMAX_DRAFT_TOPK,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "use_routing_bias": True,
        "moe_layer_freq": [0] * _MINIMAX_DRAFT_LAYERS,
        "qk_norm_type": "per_head",
        "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0,
        "routed_scaling_factor": 2.0,
        "sparse_attention_config": None,
        "dspark_block_size": _MARKOV_SPEC_K,
        "dspark_markov_rank": _MARKOV_RANK,
        "dspark_markov_head_type": "vanilla",
        "dspark_aux_gemm_precision": "bf16",
        "dspark_noise_token_id": _MINIMAX_MASK_TOKEN_ID,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": _MINIMAX_DRAFT_FFN_HIDDEN,
        "dspark_target_layer_ids": list(_MINIMAX_TARGET_LAYER_IDS),
        "dspark_config": copy.deepcopy(dspark_sub),
        "dspark_hybrid_context_fusion": False,
        "dflash_config": copy.deepcopy(dflash_sub),
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "num_nextn_predict_layers": 0,
        "use_mtp": False,
        "num_mtp_modules": 0,
        "layer_types": ["sliding_attention"] * _MINIMAX_DRAFT_LAYERS,
        "sliding_window": _MINIMAX_DRAFT_SWA,
        "v_head_dim": _MINIMAX_DRAFT_HEAD_DIM,
        "swa_head_dim": _MINIMAX_DRAFT_HEAD_DIM,
        "swa_v_head_dim": _MINIMAX_DRAFT_HEAD_DIM,
        "model_type": "",
    }
    return {
        **common_boilers,
        "transformers_version": "5.12.1",
        "model_type": "minimax_m3_vl",
        "text_config": text_cfg,
        "image_token_index": 200025,
        "video_token_index": 200026,
        "num_reward_heads": 0,
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": ["lm_head", "model.embed_tokens"],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        },
        "dspark_block_size": _MARKOV_SPEC_K,
        "dspark_markov_rank": _MARKOV_RANK,
        "dspark_markov_head_type": "vanilla",
        "dspark_aux_gemm_precision": "bf16",
        "dspark_noise_token_id": _MINIMAX_MASK_TOKEN_ID,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": _MINIMAX_DRAFT_FFN_HIDDEN,
        "dspark_target_layer_ids": list(_MINIMAX_TARGET_LAYER_IDS),
        "dspark_config": dspark_sub,
        "dspark_hybrid_context_fusion": False,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "dflash_config": dflash_sub,
        "markov_rank": _MARKOV_RANK,
        "markov_head_type": "vanilla",
        "hidden_size": _MINIMAX_DRAFT_HIDDEN,
        "vocab_size": _MINIMAX_DRAFT_VOCAB,
        "num_hidden_layers": _MINIMAX_DRAFT_LAYERS,
        "num_nextn_predict_layers": 0,
        "use_mtp": False,
        "num_mtp_modules": 0,
        "context_len": _MINIMAX_DRAFT_MAX_POS,
        "encoder_only": False,
        "language_only": False,
    }


def _main_60l_6144h_config() -> dict[str, object]:
    """Return a 60-layer, 6144-hidden canonical target config for DSpark tests."""
    cfg = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    text_cfg = dict(cfg["text_config"])
    text_cfg["hidden_size"] = _MINIMAX_DRAFT_HIDDEN
    cfg["text_config"] = text_cfg
    return cfg


def _dsv41_shaped_engram_dspark_geometry(
    *, num_layers: int = _RED_CSA2_LAYERS
) -> rf.ModelGeometry:
    """Build a DeepSeek-V4.1-shaped CSA2 + Engram + DSpark geometry."""
    base_4 = _base_csa2_geometry()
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
    assert base_4.sparse_attn is not None
    sparse = replace(
        base_4.sparse_attn,
        kv_source_layer_ids=tuple(lid for lid in _W2_DS_KV_SOURCES if lid < num_layers),
        index_source_layer_ids=tuple(
            lid for lid in _W2_DS_IDX_SOURCES if lid < num_layers
        ),
        candidate_scan_cap=16384,
        index_record_bytes=CSA2_INDEX_RECORD_BYTES,
        swa_bytes_per_tok=_CSA2_SWA_BYTES,
        o_lora_rank=512,
        o_groups=4,
    )
    draft = DraftSpec(
        kind="dspark",
        num_layers=_W2_DS_DRAFT_LAYERS,
        layer_kind="csa2",
        num_experts=_W2_DS_DRAFT_EXPERTS,
        top_k=_W2_DS_DRAFT_TOPK,
        moe_inter=1536,
        shared_inter=1536,
        block_size=_W2_DS_DRAFT_BLOCK,
        fc_in_mult=_W2_DS_DRAFT_FC_MULT,
        markov_rank=_MARKOV_RANK,
        sliding_window=_RED_CSA2_SW,
    )
    return replace(
        base_4,
        hidden=4096,
        num_layers=num_layers,
        layer_types=("csa2",) * num_layers,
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
        ffn_kinds=("moe",) * num_layers,
        n_moe_layers=num_layers,
        n_dense_layers=0,
        sparse_attn=sparse,
        host_tables=(engram_l1, engram_l14),
        draft=draft,
    )


def _minimax_shaped_msa_dspark_geometry(
    *,
    pure_swa_trunk: bool = False,
    draft_layer_kind: str = "full_attention",
    draft_sliding_window: int = 0,
) -> rf.ModelGeometry:
    """Build a MiniMax-M3.1-shaped MSA or pure-SWA trunk + DSpark geometry."""
    base = _base_msa_geometry()
    if pure_swa_trunk:
        trunk_geom = replace(
            base,
            num_layers=_W2_MINIMAX_LAYERS,
            layer_types=("swa",) * _W2_MINIMAX_LAYERS,
            sliding_window=_W2_MINIMAX_SWA,
            sparse_attn=None,
        )
    else:
        assert base.sparse_attn is not None
        layer_ids = tuple(range(_W2_MINIMAX_LAYERS))
        trunk_geom = replace(
            base,
            num_layers=_W2_MINIMAX_LAYERS,
            layer_types=("sparse_gqa",) * _W2_MINIMAX_LAYERS,
            sparse_attn=replace(
                base.sparse_attn,
                kv_source_layer_ids=layer_ids,
                index_source_layer_ids=layer_ids,
            ),
        )
    return replace(
        trunk_geom,
        draft=DraftSpec(
            kind="dspark",
            num_layers=_W2_MINIMAX_DRAFT_LAYERS,
            layer_kind=draft_layer_kind,
            sliding_window=draft_sliding_window,
            dense_inter=_W2_MINIMAX_DRAFT_INTER,
            skip_draft_kv_on_offload=True,
        ),
    )


def test_draft_spec_params_kv_offload_verify_and_pp_last_stage(tmp_path: Path) -> None:
    """Verify DraftSpec weights, KV dtype/offload, verify lm_head, and PP slice."""
    draft_dspark = DraftSpec(
        kind="dspark",
        num_layers=5,
        layer_kind="sliding_attention",
        dense_inter=2048,
        sliding_window=4096,
        block_size=7,
        fc_in_mult=5,
        markov_rank=256,
        draft_kv_dtype="fp8",
        skip_draft_kv_on_offload=True,
        single_row_lm_head_verify=True,
    )
    geom_single = replace(_base_msa_geometry(), draft=draft_dspark)
    geom_multi = replace(
        geom_single, draft=replace(draft_dspark, single_row_lm_head_verify=False)
    )
    chip = rf.CHIPS["tpu7x"]

    params = rf.param_counts(geom_single)
    unit_hbm = rf.hbm_breakdown_per_core_bytes(
        geom_single, _UNIT_DTYPES, _UNIT_PARALLEL, rf.SeqKvLayout(0, 0), chip=chip
    )
    assert abs(params.total_params - unit_hbm.weights) <= _UNIT_BYTE_TOL
    assert params.mtp > 5.0 * 1024.0 * 1024.0 + 2.0 * 32000.0 * 256.0

    int4_dt = rf.Dtypes(kv=FP4_BYTES, kv_dtype=rf.INT4_PER_TOKEN_HEAD_KV_DTYPE)
    par_tp8 = rf.Parallel(tp=8, kv_split=1)
    bd_with = rf.hbm_breakdown_per_core_bytes(
        geom_single,
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048, include_mtp_kv=True),
        chip=chip,
    )
    kv_parts_hbm = memory.kv_bytes_per_core_parts(
        geom_single,
        int4_dt,
        par_tp8,
        2048,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=False,
    )
    kv_parts_offload = memory.kv_bytes_per_core_parts(
        geom_single,
        int4_dt,
        par_tp8,
        2048,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=True,
    )
    assert kv_parts_offload[1] < kv_parts_hbm[1]
    bd_no_mtp = rf.hbm_breakdown_per_core_bytes(
        geom_single,
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048, include_mtp_kv=False),
        chip=chip,
    )
    bd_no_draft = rf.hbm_breakdown_per_core_bytes(
        replace(geom_single, draft=None),
        int4_dt,
        par_tp8,
        rf.SeqKvLayout(1, 2048),
        chip=chip,
    )
    assert bd_no_mtp.kv == pytest.approx(bd_no_draft.kv)
    expected_draft_kv = 5.0 * 2048.0 * (2.0 * 1.0 * 128.0 * FP8_BYTES)
    assert (bd_with.kv - bd_no_draft.kv) == pytest.approx(expected_draft_kv)

    spec = rf.SpecShape(batch=4, context=2048, spec_k=7)
    fl_s = rf.spec_cycle_floor(
        geom_single, chip, par_tp8, spec, rf.FloorOptions(dtypes=int4_dt)
    )
    fl_m = rf.spec_cycle_floor(
        geom_multi, chip, par_tp8, spec, rf.FloorOptions(dtypes=int4_dt)
    )
    lm_s = next(m for m in fl_s.modules if m.name == "lm_head")
    lm_m = next(m for m in fl_m.modules if m.name == "lm_head")
    assert lm_m.bf16_flops == pytest.approx(8.0 * lm_s.bf16_flops)

    draft_json = tmp_path / "draft.json"
    draft_payload = {"num_hidden_layers": 5, "dspark_block_size": 7}
    draft_json.write_text(json.dumps(draft_payload), encoding="utf-8")
    assert rf.load_draft_hf_config(None) is None
    assert rf.load_draft_hf_config(draft_json) == draft_payload

    part, peak_bd, last_total, feasible = rf.pp_stage_breakdowns(
        geom_single, _UNIT_DTYPES, rf.Parallel(tp=1, pp=2), workload=(0, 0), chip=chip
    )
    assert feasible
    assert sum(part) == geom_single.num_layers
    assert last_total == pytest.approx(peak_bd.total)


def test_pp_stage_slice_conservation_for_host_tables_and_draft() -> None:
    """Verify PP slicing attaches DraftSpec last and conserves weights/KV/state."""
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
    draft = DraftSpec(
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
    assert s0.draft is None
    assert s1.draft == draft

    head_bytes = float(2 * geom.vocab * geom.hidden) * dtypes.lm_head / float(par.tp)
    residencies: tuple[HostTableResidency, ...] = ("auto", "hbm", "host", "first")
    for mode in residencies:
        layout = rf.SeqKvLayout(2, 1024, host_table_residency=mode)
        full_bd = rf.hbm_breakdown_per_core_bytes(geom, dtypes, par, layout, chip=chip)
        bd0 = rf.hbm_breakdown_per_core_bytes(s0, dtypes, par, layout, chip=chip)
        bd1 = rf.hbm_breakdown_per_core_bytes(s1, dtypes, par, layout, chip=chip)
        assert (bd0.weights + bd1.weights - head_bytes) == pytest.approx(
            full_bd.weights
        )
        assert (bd0.kv + bd1.kv) == pytest.approx(full_bd.kv)
        assert (bd0.state + bd1.state) == pytest.approx(full_bd.state)


def test_dspark_markov_and_int8_chip_routing() -> None:
    """Verify Markov weight/FLOP scaling, zero_weights, and int8 chip routing."""
    chip_7x = rf.CHIPS["tpu7x"]
    chip_6e = replace(chip_7x, name="tpu_int8_test", int8_flops=chip_7x.fp8_flops)
    dtypes = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, w_aux=BF16_BYTES, lm_head=BF16_BYTES
    )
    par_tp2 = rf.Parallel(tp=2, moe="ep", ep=2)
    geom_markov = replace(
        _base_msa_geometry(),
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            dense_inter=512,
            sliding_window=128,
            block_size=_MARKOV_SPEC_K,
            fc_in_mult=2,
            markov_rank=_MARKOV_RANK,
        ),
    )
    spec = rf.SpecShape(batch=4, context=1024, spec_k=_MARKOV_SPEC_K)
    fl_k7 = rf.spec_cycle_floor(
        geom_markov, chip_7x, par_tp2, spec, rf.FloorOptions(dtypes=dtypes)
    )
    fl_k1 = rf.spec_cycle_floor(
        geom_markov,
        chip_7x,
        par_tp2,
        replace(spec, spec_k=1),
        rf.FloorOptions(dtypes=dtypes),
    )
    mk7 = next(m for m in fl_k7.modules if m.name == "draft_markov")
    mk1 = next(m for m in fl_k1.modules if m.name == "draft_markov")
    expected_elems = float(2 * geom_markov.vocab * _MARKOV_RANK // par_tp2.tp)
    assert mk7.hbm_bytes == pytest.approx(expected_elems * BF16_BYTES)
    assert mk7.bf16_flops == pytest.approx(float(_MARKOV_SPEC_K) * mk1.bf16_flops)

    step_shape = rf.StepShape(batch=4, rows_per_seq=1, context=1024)
    b_w = rf.unpadded_strict_resource_buckets(
        geom_markov,
        chip_7x,
        par_tp2,
        step_shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=_MARKOV_SPEC_K, zero_weights=False),
    )
    b_z = rf.unpadded_strict_resource_buckets(
        geom_markov,
        chip_7x,
        par_tp2,
        step_shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=_MARKOV_SPEC_K, zero_weights=True),
    )
    assert b_z[0] < b_w[0]
    assert b_z[1] == pytest.approx(b_w[1])

    int8_dt = rf.Dtypes(
        w_dense=rf_constants.INT8_BYTES,
        w_dense_dtype="int8",
        w_aux=rf_constants.INT8_BYTES,
        w_aux_dtype="int8",
        lm_head=rf_constants.INT8_BYTES,
        lm_head_dtype="int8",
        act="a8",
        w_mtp_dense=rf_constants.INT8_BYTES,
        w_mtp_dense_dtype="int8",
        w_mtp_aux=rf_constants.INT8_BYTES,
        w_mtp_aux_dtype="int8",
    )
    fc_6e = draft_fc_module(
        geom_markov, rf.Parallel(tp=8), (1.0, 1), int8_dt, chip=chip_6e
    )
    fc_7x = draft_fc_module(
        geom_markov, rf.Parallel(tp=8), (1.0, 1), int8_dt, chip=chip_7x
    )
    assert fc_6e.int8_flops > 0.0
    assert fc_6e.bf16_flops == 0.0
    assert fc_7x.bf16_flops > 0.0
    assert fc_7x.int8_flops == 0.0


@pytest.mark.parametrize("mtp_layers_count", [2, 4])
def test_multilayer_mtp_draft_decode_runs_one_layer_and_one_fc(
    mtp_layers_count: int,
) -> None:
    """Verify multi-layer MTP DraftSpec decode runs 1 layer and 1 FC per step."""
    chip = rf.CHIPS["tpu7x"]
    dtypes = rf.Dtypes(w_dense=FP8_BYTES, w_aux=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=4)
    draft_1 = DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        dense_inter=512,
        fc_in_mult=2,
    )
    base_geom = replace(
        _base_msa_geometry(), sparse_attn=None, layer_types=("gqa",) * 4
    )
    opts = rf.FloorOptions(dtypes=dtypes)
    dec_1 = rf.spec_cycle_floor(
        replace(base_geom, draft=draft_1),
        chip,
        par,
        rf.SpecShape(batch=4, context=128, spec_k=3),
        opts,
    )
    dec_n = rf.spec_cycle_floor(
        replace(base_geom, draft=replace(draft_1, num_layers=mtp_layers_count)),
        chip,
        par,
        rf.SpecShape(batch=4, context=128, spec_k=3),
        opts,
    )
    assert dec_n.serial_estimate_s == pytest.approx(dec_1.serial_estimate_s)


@pytest.mark.parametrize(
    ("block_size", "num_layers", "accept_len", "expected_k"),
    [(7, 3, 2.5, 7), (1, 5, 2.5, 5), (3, 2, 5.2, 5)],
)
def test_resolve_spec_k_with_draft_spec(
    block_size: int,
    num_layers: int,
    accept_len: float,
    expected_k: int,
) -> None:
    """Verify resolve_spec_k picks max(block_size, num_layers, ceil(accept_len)-1)."""
    draft = DraftSpec(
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
            DraftSpec(
                kind="dspark",
                num_layers=3,
                layer_kind="full_attention",
                num_experts=128,
                top_k=8,
                sliding_window=0,
                block_size=4,
                fc_in_mult=2,
                attn_output_gate=False,
            ),
        ),
        ({"text_config": _dense_dspark_draft_config()}, _expected_dense_dspark_spec()),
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
            DraftSpec(
                kind="dspark",
                num_layers=2,
                layer_kind="swa",
                sliding_window=256,
                block_size=6,
                fc_in_mult=4,
                attn_output_gate=False,
            ),
        ),
        (
            {
                "architectures": ["Eagle3DraftModel"],
                "model_type": "eagle3",
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "full_attention"],
            },
            DraftSpec(
                kind="mtp",
                num_layers=2,
                layer_kind="full_attention",
                sliding_window=0,
                attn_output_gate=False,
            ),
        ),
    ],
)
def test_from_hf_config_draft_spec_variants(
    draft_config: dict[str, object],
    expected_spec: DraftSpec,
) -> None:
    """Verify from_hf_config DraftSpec parsing across DSpark, DFlash, and Eagle3."""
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
        (
            {
                "architectures": ["MysterySpeculativeDraftModel"],
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "full_attention"],
            },
            rf.UnsupportedArchitectureError,
            "Unsupported draft",
        ),
        (
            {
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "full_attention"],
            },
            rf.UnsupportedArchitectureError,
            "Draft config must",
        ),
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [60]},
            ValueError,
            "0-based",
        ),
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [-1]},
            ValueError,
            "0-based",
        ),
        (
            {"num_hidden_layers": 2, "dspark_target_layer_ids": [3, 3]},
            ValueError,
            "Duplicate",
        ),
        (
            {
                "num_hidden_layers": 5,
                "layer_types": ["sliding_attention", "sliding_attention"],
            },
            ValueError,
            "must match draft num_hidden_layers",
        ),
        ({"num_hidden_layers": 2, "dspark_block_size": 0}, ValueError, ">= 1"),
        ({"num_hidden_layers": 2, "dspark_block_size": -2}, ValueError, ">= 1"),
        (
            {
                "num_hidden_layers": 2,
                "dspark_n_routed_experts": 64,
                "dspark_num_experts_per_tok": 0,
            },
            ValueError,
            "0 < top_k <= num_experts",
        ),
        (
            {
                "num_hidden_layers": 2,
                "dspark_n_routed_experts": 64,
                "dspark_num_experts_per_tok": 128,
            },
            ValueError,
            "0 < top_k <= num_experts",
        ),
    ],
)
def test_companion_draft_config_validation_and_fail_closed(
    draft_config: dict[str, object],
    exc_type: type[Exception],
    match_text: str,
) -> None:
    """Verify companion draft validation rejects invalid schemas and architectures."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    with pytest.raises(exc_type, match=match_text):
        rf.from_hf_config(base_cfg, draft_config=draft_config)


def test_inline_dspark_and_nested_mtp_layers_validation() -> None:
    """Verify inline DSpark dense FFN and nested mtp.num_hidden_layers validation."""
    identity = ModelIdentity("synthetic", "synthetic", ())
    glm_base = load_locked_config("glm_5_2_fp8.json")
    expected_dense_inter = 8192
    expected_nested_layers = 2
    geom_dense = _extract_geometry_for_identity(
        {
            **glm_base,
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
            "dspark_use_dense_ffn": True,
            "dspark_ffn_hidden_size": expected_dense_inter,
        },
        identity,
    )
    assert geom_dense.draft is not None
    assert geom_dense.draft.num_experts == 0
    assert geom_dense.draft.dense_inter == expected_dense_inter

    with pytest.raises(ValueError, match="FFN"):
        _extract_geometry_for_identity(
            {**glm_base, "num_nextn_predict_layers": 1, "dspark_block_size": 5},
            identity,
        )

    qwen_base = load_locked_config("qwen3_5_397b_fp8.json")
    qwen_tc = dict(qwen_base["text_config"])
    with pytest.raises(ValueError, match="num_hidden_layers"):
        _extract_geometry_for_identity(
            {
                **qwen_base,
                "text_config": {
                    **qwen_tc,
                    "mtp_num_hidden_layers": 1,
                    "mtp": {"num_hidden_layers": 3, "layer_types": ["full_attention"]},
                },
            },
            identity,
        )

    qwen_nested = {
        k: v
        for k, v in qwen_tc.items()
        if k
        not in ("mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_modules")
    }
    qwen_nested["mtp"] = {
        "num_hidden_layers": expected_nested_layers,
        "layer_types": ["full_attention", "full_attention"],
    }
    geom_nested = _extract_geometry_for_identity(
        {**qwen_base, "text_config": qwen_nested}, identity
    )
    assert geom_nested.draft is not None
    assert geom_nested.draft.num_layers == expected_nested_layers
    assert geom_nested.mtp_layers == expected_nested_layers


def test_draft_layer_geometry_dims_and_swa_only_csa2() -> None:
    """Verify draft_layer_geometry clears MLA/indexer dims and sets swa_only_csa2."""
    glm_target = rf.from_hf_config(load_locked_config("glm_5_2_fp8.json"))
    gqa_draft = DraftSpec(
        kind="dspark", num_layers=2, layer_kind="full_attention", dense_inter=4096
    )
    dg_gqa = draft_layer_geometry(replace(glm_target, draft=gqa_draft))
    assert (dg_gqa.kv_lora_rank, dg_gqa.q_lora_rank, dg_gqa.qk_nope_head_dim) == (
        0,
        0,
        0,
    )
    assert (dg_gqa.qk_rope_head_dim, dg_gqa.v_head_dim) == (0, 0)
    assert (dg_gqa.index_n_heads, dg_gqa.index_head_dim, dg_gqa.index_topk) == (0, 0, 0)
    assert kv_bytes_per_token_per_layer(
        dg_gqa, rf.Dtypes(), rf.Parallel(tp=8), "full_attention"
    ) == pytest.approx(
        kv_bytes_per_token_per_layer(
            replace(dg_gqa, layer_types=("gqa", "gqa")),
            rf.Dtypes(),
            rf.Parallel(tp=8),
            "gqa",
        ),
        rel=1e-12,
    )

    # CSA2 draft inherits swa_only_csa2=True directly on SparseAttnSpec.
    csa_base = _base_csa2_geometry()
    assert csa_base.sparse_attn is not None
    csa_geom = replace(
        csa_base,
        index_topk=256,
        sliding_window=_DRAFT_SWA_WINDOW,
        sparse_attn=replace(csa_base.sparse_attn, kv_source_layer_ids=(3,)),
        draft=DraftSpec(
            kind="mtp",
            num_layers=1,
            layer_kind="csa2",
            sliding_window=_DRAFT_SWA_WINDOW,
        ),
    )
    draft_csa = draft_layer_geometry(csa_geom)
    assert draft_csa.sparse_attn is not None
    assert draft_csa.sparse_attn.swa_only_csa2 is True
    assert draft_csa.index_n_heads == 0
    assert draft_csa.index_head_dim == 0
    assert draft_csa.index_topk == 0
    assert draft_csa.sparse_attn.index_record_bytes == 0.0
    assert draft_csa.sparse_attn.candidate_scan_cap == 0
    assert draft_csa.sliding_window == _DRAFT_SWA_WINDOW

    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    main_geom = replace(rf.from_hf_config(base_cfg), sliding_window=_RED_CSA2_SW)
    assert (
        draft_layer_geometry(
            replace(main_geom, draft=replace(gqa_draft, sliding_window=0))
        ).sliding_window
        == 0
    )
    dense_draft_cfg: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "num_local_experts": 0,
        "intermediate_size": _RED_DRAFT_DENSE_INTER,
        "layer_types": ["full_attention", "full_attention"],
        "sliding_window": 0,
        "num_attention_heads": _RED_DRAFT_HEADS,
        "num_key_value_heads": _RED_DRAFT_KV_HEADS,
        "head_dim": _RED_DRAFT_HEAD_DIM,
    }
    dg_heads = draft_layer_geometry(
        rf.from_hf_config(base_cfg, draft_config=dense_draft_cfg)
    )
    assert (dg_heads.num_heads, dg_heads.num_kv_heads, dg_heads.head_dim) == (
        _RED_DRAFT_HEADS,
        _RED_DRAFT_KV_HEADS,
        _RED_DRAFT_HEAD_DIM,
    )
    with pytest.raises(ValueError, match="hidden_size"):
        rf.from_hf_config(
            base_cfg,
            draft_config={**dense_draft_cfg, "hidden_size": main_geom.hidden // 2},
        )


def test_companion_draft_dtypes_nvfp4_and_variants() -> None:
    """Verify DraftSpec MTP pricing on NVFP4 and clearing/pricing across variants."""
    q4_cfg = load_locked_config("qwen3_5_397b_nvfp4.json")
    base_geom = rf.from_hf_config(q4_cfg)
    draft_spec = DraftSpec(
        kind="mtp",
        num_layers=1,
        layer_kind="full_attention",
        num_experts=base_geom.num_experts,
        top_k=base_geom.top_k,
        moe_inter=base_geom.moe_inter,
        shared_inter=base_geom.shared_inter,
        dense_inter=base_geom.dense_inter,
    )
    geom = replace(base_geom, draft=draft_spec, mtp_layers=0)
    dtypes = rf.dtypes_from_hf_config(q4_cfg)
    assert dtypes.w_mtp is not None
    assert dtypes.w_mtp > dtypes.w_expert
    chip = rf.CHIPS["tpu7x"]
    par = rf.Parallel(tp=4, dp=1, pp=1, ep=4)
    layout = rf.SeqKvLayout(seqs_per_dp=1, context=1024, include_mtp_kv=True)
    hbm_w = memory.hbm_breakdown_per_core_bytes(geom, dtypes, par, layout, chip=chip)
    hbm_no = memory.hbm_breakdown_per_core_bytes(
        geom, replace(dtypes, w_mtp=dtypes.w_expert), par, layout, chip=chip
    )
    assert hbm_w.weights > hbm_no.weights

    no_draft = replace(geom, draft=None, mtp_layers=0)
    bf16_draft_dt = resolve_mtp_dtypes(dtypes)
    expected_b = (
        memory.hbm_breakdown_per_core_bytes(
            geom, bf16_draft_dt, par, layout, chip=chip
        ).weights
        - memory.hbm_breakdown_per_core_bytes(
            no_draft, bf16_draft_dt, par, layout, chip=chip
        ).weights
    )
    actual_b = (
        hbm_w.weights
        - memory.hbm_breakdown_per_core_bytes(
            no_draft, dtypes, par, layout, chip=chip
        ).weights
    )
    assert actual_b == pytest.approx(expected_b, rel=1e-9)

    q4_no_ign = copy.deepcopy(q4_cfg)
    q4_no_ign["quantization_config"]["ignore"] = [
        p
        for p in q4_no_ign["quantization_config"].get("ignore", [])
        if "mtp" not in str(p).lower()
    ]
    mxfp8_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "quantization_config": {"quant_method": "mxfp8"},
    }
    dt_clear = rf.dtypes_from_hf_config(
        q4_cfg, serving_bound=False, draft_config=mxfp8_draft
    )
    assert dt_clear.w_mtp is None
    assert dt_clear.w_mtp_dtype is None
    assert resolve_mtp_dtypes(dt_clear).w_dense == pytest.approx(MXFP8_BYTES)
    assert resolve_mtp_dtypes(dt_clear).act == "a8"

    dt_narrow = rf.dtypes_from_hf_config(
        q4_no_ign, serving_bound=False, draft_config=mxfp8_draft
    )
    assert dt_narrow.w_mtp_expert == pytest.approx(MXFP8_BYTES)
    assert resolve_mtp_dtypes(dt_narrow).act == "a8"

    wide_bf16: dict[str, object] = {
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
    dt_wide = rf.dtypes_from_hf_config(
        q4_no_ign, serving_bound=False, draft_config=wide_bf16
    )
    assert dt_wide.w_mtp_expert == pytest.approx(BF16_BYTES)
    assert resolve_mtp_dtypes(dt_wide).act == "a16"

    unquant_bf16: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
        "torch_dtype": "bfloat16",
    }
    dt_unq = rf.dtypes_from_hf_config(
        q4_no_ign, serving_bound=False, draft_config=unquant_bf16
    )
    assert dt_unq.w_mtp_dense == pytest.approx(BF16_BYTES)
    assert dt_unq.w_mtp_expert == pytest.approx(BF16_BYTES)


def test_draft_kv_dtypes_provenance_and_html_header() -> None:
    """Verify draft_kv_dtypes precedence, HTML provenance, and no-op flag diff."""
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=DraftSpec(
            kind="mtp", num_layers=1, layer_kind="full_attention", draft_kv_dtype="fp8"
        ),
    )
    flag_bf16 = rf.Dtypes(kv=BF16_BYTES, kv_dtype="bf16", kv_source="flag")
    assert modules.draft_kv_dtypes(geom, flag_bf16).kv_dtype == "fp8"
    assert (
        modules.draft_kv_dtypes(
            geom, replace(flag_bf16, draft_kv_dtype="bf16", draft_kv_source="flag")
        ).kv_dtype
        == "bf16"
    )
    assert (
        modules.draft_kv_dtypes(
            replace(geom, draft=replace(geom.draft, draft_kv_dtype="")), flag_bf16
        ).kv_dtype
        == "bf16"
    )

    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    draft_cfg: dict[str, object] = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 4096,
    }
    geom_arch = rf.from_hf_config(qwen_cfg, draft_config=draft_cfg)
    args_kv = cli.build_parser().parse_args(
        ["solve", "--config", "dummy.json", "--kv-dtype", "bf16"]
    )
    dt_arch = cli.resolve_dtypes_from_args(
        args_kv, qwen_cfg, geometry=geom_arch, draft_config=draft_cfg
    )
    assert (dt_arch.draft_kv_dtype, dt_arch.draft_kv_source) == ("fp8", "arch_default")
    dt_cfg = cli.resolve_dtypes_from_args(
        args_kv,
        qwen_cfg,
        geometry=rf.from_hf_config(
            qwen_cfg, draft_config={**draft_cfg, "draft_kv_dtype": "bf16"}
        ),
        draft_config={**draft_cfg, "draft_kv_dtype": "bf16"},
    )
    assert (dt_cfg.draft_kv_dtype, dt_cfg.draft_kv_source) == ("bf16", "draft_config")

    scen = make_scenario(
        "s1-arch", isl=2048, osl=128, accept_len=3.0, concurrencies=(8,)
    )
    plan = rf.solve_serving_plan(
        geom_arch,
        dt_arch,
        rf.CHIPS["tpu7x"],
        scen,
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    payload = rf.build_solve_payload(plan, chip=rf.CHIPS["tpu7x"], dtypes=dt_arch)
    assert "--draft-kv-dtype" not in {
        e["flag"] for e in payload["provenance"]["supplied_values"]
    }
    vis_arch = re.sub(
        r"<script.*?</script>", "", rf.render_html(payload), flags=re.DOTALL
    )
    assert "draft_kv=fp8 (1B, arch_default)" in vis_arch

    flag_pay = rf.build_solve_payload(
        plan,
        chip=rf.CHIPS["tpu7x"],
        dtypes=replace(dt_arch, draft_kv_dtype="bf16", draft_kv_source="flag"),
    )
    vis_flag = re.sub(
        r"<script.*?</script>", "", rf.render_html(flag_pay), flags=re.DOTALL
    )
    assert "draft_kv=bf16 (2B, flag)" in vis_flag

    # No-op main weight flag repricing draft FP8 -> BF16 records w_mtp_dense_dtype diff.
    bf16_main = copy.deepcopy(qwen_cfg)
    bf16_main.pop("quantization_config", None)
    if isinstance(bf16_main.get("text_config"), dict):
        bf16_main["text_config"].pop("quantization_config", None)
    dt_reprice = cli.resolve_dtypes_from_args(
        cli.build_parser().parse_args(
            ["solve", "--config", "dummy.json", "--weight-dtype", "bf16"]
        ),
        bf16_main,
        draft_config={**draft_cfg, "quantization_config": {"quant_method": "fp8"}},
    )
    assert any(d.field == "w_mtp_dense_dtype" for d in dt_reprice.hf_config_diffs)


def test_draft_cli_flags_precedence_and_fail_closed() -> None:
    """Verify --draft-kv-dtype CLI precedence, provenance, and fail-closed exits."""
    qwen_path = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    glm_path = str(FIXTURES_DIR / "glm_5_2_fp8.json")
    qwen_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    qwen_geom = rf.from_hf_config(qwen_cfg)
    draft_geom = replace(
        qwen_geom,
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            draft_kv_dtype="fp8",
        ),
    )
    parser = cli.build_parser()
    kv_args = parser.parse_args(
        ["solve", "--config", qwen_path, "--max-chips", "8", "--kv-dtype", "bf16"]
    )
    dt_kv = cli.resolve_dtypes_from_args(
        kv_args, qwen_cfg, geometry=cli.validate_cli_geometry_flags(kv_args, draft_geom)
    )
    assert modules.draft_kv_dtypes(draft_geom, dt_kv).kv_dtype == "fp8"

    dkv_args = parser.parse_args(
        [
            "solve",
            "--config",
            qwen_path,
            "--max-chips",
            "8",
            "--kv-dtype",
            "int4_per_token_head",
            "--draft-kv-dtype",
            "bf16",
        ]
    )
    dt_dkv = cli.resolve_dtypes_from_args(
        dkv_args,
        qwen_cfg,
        geometry=cli.validate_cli_geometry_flags(dkv_args, draft_geom),
    )
    assert modules.draft_kv_dtypes(draft_geom, dt_dkv).kv_dtype == "bf16"

    for subcmd in (
        ["inspect", "--config", qwen_path, "--draft-kv-dtype", "bf16"],
        [
            "solve",
            "--config",
            qwen_path,
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "4",
            "--draft-kv-dtype",
            "bf16",
        ],
        ["solve", "--assumptions", "--config", glm_path, "--draft-kv-dtype", "fp8"],
    ):
        try:
            rc = cli.main(subcmd)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        assert rc == _CLI_USAGE_EXIT


def test_model_lockin_optional_draft_fixture_and_digest(tmp_path: Path) -> None:
    """Verify manifest lock-in enforces optional draft_fixture SHA-256."""
    base_manifest = json.loads(
        (FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    for entry in base_manifest["checkpoints"]:
        (tmp_path / entry["fixture"]).write_bytes(
            (FIXTURES_DIR / entry["fixture"]).read_bytes()
        )
        if entry.get("draft_fixture") is not None:
            df = entry["draft_fixture"]
            (tmp_path / df).write_bytes((FIXTURES_DIR / df).read_bytes())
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
    base_manifest["checkpoints"][0]["draft_fixture"] = draft_name
    base_manifest["checkpoints"][0]["draft_sha256_b64"] = base64.b64encode(
        hashlib.sha256(draft_bytes).digest()
    ).decode("ascii")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
    test_model_lockin.verify_model_manifest(manifest_path, tmp_path)

    base_manifest["checkpoints"][0]["draft_sha256_b64"] = "bad_digest=="
    manifest_path.write_text(json.dumps(base_manifest), encoding="utf-8")
    with pytest.raises(AssertionError):
        test_model_lockin.verify_model_manifest(manifest_path, tmp_path)


def test_qsa_draft_ring_state_and_offload_kv_rule_grid() -> None:
    """Verify QSA draft ring state scaling and offload/include_mtp_kv rule grid."""
    chip = rf.CHIPS["tpu7x"]
    fp8_dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    bf16_dt = replace(fp8_dt, kv=BF16_BYTES)
    qsa_no = replace(_qsa_only_geometry(), num_kv_heads=4)
    qsa_yes = replace(
        qsa_no,
        draft=DraftSpec(
            kind="mtp", num_layers=2, layer_kind="indexed_attention", dense_inter=512
        ),
    )
    assert qsa_no.sparse_attn is not None
    qsa_idx4_no = replace(
        qsa_no, sparse_attn=replace(qsa_no.sparse_attn, indexer_kv_heads=4)
    )
    qsa_idx4_yes = replace(qsa_idx4_no, draft=qsa_yes.draft)
    ring_layers = 4
    for tp_deg in (1, 2, 4):
        par = rf.Parallel(tp=tp_deg, pp=1)
        bd_no = rf.hbm_breakdown_per_core_bytes(
            qsa_no, fp8_dt, par, rf.SeqKvLayout(2, 0, include_mtp_kv=True), chip=chip
        )
        bd_off = rf.hbm_breakdown_per_core_bytes(
            qsa_yes, fp8_dt, par, rf.SeqKvLayout(2, 0, include_mtp_kv=False), chip=chip
        )
        bd_on = rf.hbm_breakdown_per_core_bytes(
            qsa_yes, fp8_dt, par, rf.SeqKvLayout(2, 0, include_mtp_kv=True), chip=chip
        )
        bd_bf16 = rf.hbm_breakdown_per_core_bytes(
            qsa_yes, bf16_dt, par, rf.SeqKvLayout(2, 0, include_mtp_kv=True), chip=chip
        )
        expected = float(ring_layers) * _QSA_FIXED_STATE_BYTES
        assert bd_no.state == pytest.approx(expected)
        assert bd_off.state == pytest.approx(expected)
        assert (bd_on.state - bd_no.state) == pytest.approx(expected)
        assert bd_bf16.state == pytest.approx(bd_on.state)
        bd_i4_no = rf.hbm_breakdown_per_core_bytes(
            qsa_idx4_no,
            fp8_dt,
            par,
            rf.SeqKvLayout(2, 0, include_mtp_kv=True),
            chip=chip,
        )
        bd_i4_yes = rf.hbm_breakdown_per_core_bytes(
            qsa_idx4_yes,
            fp8_dt,
            par,
            rf.SeqKvLayout(2, 0, include_mtp_kv=True),
            chip=chip,
        )
        assert (bd_i4_yes.state - bd_i4_no.state) == pytest.approx(
            expected / float(tp_deg)
        )

    par8 = rf.Parallel(tp=8, kv_split=1, ranks_per_chip=chip.cores_per_chip)
    for dk, lk, skip_off, off_on, inc_mtp in itertools.product(
        ("mtp", "dspark"),
        ("sliding_attention", "indexed_attention", "full_attention"),
        (False, True),
        (False, True),
        (False, True),
    ):
        draft = DraftSpec(
            kind=dk,
            num_layers=2,
            layer_kind=lk,
            dense_inter=1024,
            sliding_window=512 if lk == "sliding_attention" else 0,
            skip_draft_kv_on_offload=skip_off,
        )
        geom = replace(qsa_no, draft=draft)
        lin, fix = memory.kv_bytes_per_core_parts(
            geom,
            fp8_dt,
            par8,
            4096,
            include_mtp_kv=inc_mtp,
            chip=chip,
            kv_offload_enabled=off_on,
        )
        lin_b, fix_b = memory.kv_bytes_per_core_parts(
            qsa_no,
            fp8_dt,
            par8,
            4096,
            include_mtp_kv=inc_mtp,
            chip=chip,
            kv_offload_enabled=off_on,
        )
        bd = rf.hbm_breakdown_per_core_bytes(
            geom,
            fp8_dt,
            par8,
            rf.SeqKvLayout(2, 4096, include_mtp_kv=inc_mtp),
            chip=chip,
        )
        bd_b = rf.hbm_breakdown_per_core_bytes(
            qsa_no,
            fp8_dt,
            par8,
            rf.SeqKvLayout(2, 4096, include_mtp_kv=inc_mtp),
            chip=chip,
        )
        if not inc_mtp:
            assert lin == pytest.approx(lin_b)
            assert fix == pytest.approx(fix_b)
            assert bd.kv == pytest.approx(bd_b.kv)
            assert bd.state == pytest.approx(bd_b.state)
        elif skip_off and off_on:
            assert lin == pytest.approx(lin_b)
            assert fix == pytest.approx(fix_b)
            assert bd.kv > bd_b.kv or lk == "indexed_attention"
        else:
            assert (lin > lin_b) or (fix > fix_b)


def test_skip_draft_kv_host_prefix_and_steady_state_cap() -> None:
    """Verify skip_draft_kv host-prefix expansion, batch cap, and linear draft KV."""
    chip = rf.CHIPS["tpu7x"]
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=8, kv_split=1)
    draft_lin = DraftSpec(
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
        geom_skip, dt, par, 4096, physical=False, include_mtp_kv=True, chip=chip
    )
    w_b = rf.hbm_footprint_per_core_bytes(
        geom_skip, dt, par, rf.SeqKvLayout(0, 0), chip=chip
    )
    kv_fit = rf.KvFitInput(
        working_set_batch=16,
        ctx_full=4096,
        hbm_limit_b=w_b + 512.0 * float(1 << 20),
        w_base_b=w_b,
        b_kv_phys_core=b_kv,
        offload_b_per_core=64.0 * float(1 << 20),
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=fix_kv,
        include_mtp_kv=True,
    )
    assert (
        memory.kv_capacity_and_hit_rate(geom_skip, dt, par, 16, kv_fit, chip=chip)[0]
        > (
            memory.kv_capacity_and_hit_rate(
                geom_noskip, dt, par, 16, kv_fit, chip=chip
            )[0]
        )
    )

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    g_linear = replace(
        bundle.geometry,
        draft=DraftSpec(
            kind="dspark",
            num_layers=16,
            layer_kind="full_attention",
            sliding_window=0,
            dense_inter=4096,
        ),
    )
    ctx = replace(
        _solve_ctx_for_test(
            g_linear,
            bundle.dtypes,
            chip,
            make_scenario(
                "cap", isl=32768, osl=4096, accept_len=3.0, concurrencies=(256,)
            ),
        ),
        spec_k=2,
    )
    par_ep = rf.Parallel(tp=8, ep=8, moe="ep")
    assert _stage_steady_state_cap(ctx, g_linear, par_ep, (50e9, 0.0)) < (
        0.75
        * _stage_steady_state_cap(
            replace(ctx, geometry=replace(g_linear, draft=None)),
            replace(g_linear, draft=None),
            par_ep,
            (50e9, 0.0),
        )
    )


def test_steady_state_batch_cap_accounts_for_draft_swa_kv() -> None:
    """Verify steady-state batch cap shrinks when draft has sliding_window > 0."""
    chip = rf.CHIPS["tpu7x"]
    geom = replace(
        _base_msa_geometry(),
        sliding_window=0,
        layer_types=("gqa",) * 4,
        sparse_attn=None,
        draft=DraftSpec(
            kind="dspark",
            num_layers=4,
            layer_kind="sliding_attention",
            dense_inter=512,
            sliding_window=1024,
            skip_draft_kv_on_offload=True,
        ),
    )
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    small_chip = replace(chip, hbm_bytes=45 * (1 << 20))
    scen = replace(
        rf.build_example_scenario("chat-8k1k"),
        isl=4096,
        osl=512,
        prefix_hit_rate=0.95,
        accept_len=2.0,
        concurrencies=(1, 16, 64),
        think_time_s=None,
    )
    opts = rf.SolveOptions(
        mode="mixed",
        max_chips=8,
        hbm_reserve_gb=0.0,
        topologies=(rf.TOPOLOGIES["2x2x1"],),
        compute_crossovers=False,
    )
    caps = []
    for g, s in (
        (replace(geom, draft=None), replace(scen, accept_len=1.0)),
        (geom, scen),
        (geom, replace(scen, kv_offload_gb=1e-6)),
    ):
        plan = rf.solve_serving_plan(g, dt, small_chip, s, opts)
        pts = [
            pt
            for pt in plan.candidates
            if pt.decode_pool.tp == _SWA_TP
            and pt.decode_pool.pp == 1
            and pt.concurrency == _SWA_CONCURRENCY
            and pt.decode_pool.resident_batch_cap is not None
            and pt.kv_cache_capacity_tokens is not None
        ]
        assert pts
        caps.append(max(int(p.decode_pool.resident_batch_cap) for p in pts))
    assert 0 < caps[1] < caps[0]
    assert caps[2] == caps[1]


def test_pp_skip_draft_kv_preserves_draftless_stage_kv_and_offload_parts() -> None:
    """Verify PP>1 skip_draft_kv_on_offload matches draftless peak KV and offload."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=BF16_BYTES)
    geom_w = replace(
        _base_msa_geometry(),
        layer_types=("mla", "mla", "gqa", "gqa"),
        num_heads=16,
        sparse_attn=None,
        kv_lora_rank=128,
        q_lora_rank=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        draft=DraftSpec(
            kind="mtp",
            num_layers=1,
            layer_kind="full_attention",
            dense_inter=512,
            skip_draft_kv_on_offload=True,
        ),
    )
    geom_no = replace(geom_w, draft=None)
    assert geom_w.draft is not None
    geom_noskip = replace(
        geom_w, draft=replace(geom_w.draft, skip_draft_kv_on_offload=False)
    )
    scen = make_scenario(
        "pp-skip-offload",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=2.0,
        spec_tokens=1,
        concurrencies=(8,),
        kv_offload_gb=64.0,
    )
    par_pp2 = rf.Parallel(tp=2, pp=2, ranks_per_chip=chip.cores_per_chip)
    prof_d = _decode_capacity_profile(
        _solve_ctx_for_test(geom_w, dt, chip, scen), par_pp2
    )
    prof_n = _decode_capacity_profile(
        _solve_ctx_for_test(
            geom_no, dt, chip, replace(scen, accept_len=1.0, spec_tokens=None)
        ),
        par_pp2,
    )
    assert prof_d.kv_bytes_core > prof_n.kv_bytes_core
    assert prof_d.offload_kv_bytes_core == pytest.approx(prof_n.kv_bytes_core)
    assert prof_d.stage_memory_parts is not None
    assert prof_n.stage_memory_parts is not None
    kv_fit_d = rf.KvFitInput(
        working_set_batch=8,
        ctx_full=2304,
        hbm_limit_b=0.0,
        w_base_b=prof_d.w_base_b,
        b_kv_phys_core=prof_d.kv_bytes_core,
        offload_b_per_core=32.0 * float(1 << 30),
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=prof_d.fixed_kv_per_seq_b,
        include_mtp_kv=True,
        stage_memory_parts=prof_d.stage_memory_parts,
        offload_kv_per_tok_bytes=prof_d.offload_kv_bytes_core,
    )
    cap_d = memory.kv_capacity_and_hit_rate(
        geom_w, dt, par_pp2, 8, kv_fit_d, chip=chip
    )[0]
    cap_n = memory.kv_capacity_and_hit_rate(
        geom_no,
        dt,
        par_pp2,
        8,
        replace(
            kv_fit_d,
            w_base_b=prof_n.w_base_b,
            b_kv_phys_core=prof_n.kv_bytes_core,
            fixed_kv_per_seq_bytes=prof_n.fixed_kv_per_seq_b,
            stage_memory_parts=prof_n.stage_memory_parts,
            offload_kv_per_tok_bytes=prof_n.offload_kv_bytes_core,
        ),
        chip=chip,
    )[0]
    assert cap_d == pytest.approx(cap_n)
    cap_noskip = memory.kv_capacity_and_hit_rate(
        geom_noskip,
        dt,
        par_pp2,
        8,
        replace(kv_fit_d, hbm_limit_b=float(chip.hbm_bytes)),
        chip=chip,
    )[0]
    cap_skip_hbm = memory.kv_capacity_and_hit_rate(
        geom_w,
        dt,
        par_pp2,
        8,
        replace(kv_fit_d, hbm_limit_b=float(chip.hbm_bytes)),
        chip=chip,
    )[0]
    assert cap_skip_hbm > cap_noskip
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
        pp_layer_partition=prof_d.pp_stage_partition,
    )
    lookup_opts = _KvLookupOptions(include_mtp_kv=True, kv_offload_enabled=True)
    lookup_w = _KvPartsLookup(geom_w, dt, chip, lookup_opts)
    lookup_n = _KvPartsLookup(geom_no, dt, chip, lookup_opts)
    lookup_noskip = _KvPartsLookup(geom_noskip, dt, chip, lookup_opts)
    hbm_w = lookup_w(pool, 2304)
    off_w = lookup_w.offload_kv_parts(pool, 2304)
    off_n = lookup_n.offload_kv_parts(pool, 2304)
    assert off_w[0] < hbm_w[0]
    assert off_w == pytest.approx(off_n)
    tight_pool = replace(pool, hbm_limit_gb=0.0, kv_offload_gb=0.001)
    ratio_req = _SweepKvRequest(
        pool=tight_pool, working_set_batch=2048, ctx_len=2304, b_res_fixed=1
    )
    ratio_w = lookup_w.calc_kv_ratios(ratio_req, scen)
    ratio_noskip = lookup_noskip.calc_kv_ratios(ratio_req, scen)
    assert ratio_w[2] == pytest.approx(off_n[0])
    assert ratio_w[0] > ratio_noskip[0]


def test_offload_pcie_loops_honor_skip_draft_kv() -> None:
    """Check mixed and disagg prefill offload PCIe loops honor skip_draft_kv."""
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
        dense_inter=4096,
        skip_draft_kv_on_offload=True,
    )
    d_noskip = replace(d_skip, skip_draft_kv_on_offload=False)
    scen = make_scenario(
        "d8-offload-skip",
        isl=65536,
        osl=64,
        prefix_hit_rate=0.90,
        accept_len=3.0,
        concurrencies=(16,),
        kv_offload_gb=2048.0,
        kv_working_set_turns=50.0,
    )
    for mode, max_chips, extra in (
        ("mixed", 4, {"include_pairs": False}),
        ("disagg", 8, {"include_pairs": True}),
    ):
        opts = rf.SolveOptions(
            mode=mode,
            max_chips=max_chips,
            hbm_utilization=0.06,
            compute_crossovers=False,
            **extra,
        )
        p_s = rf.solve_serving_plan(
            replace(g4, draft=d_skip), bundle.dtypes, chip, scen, opts
        )
        p_n = rf.solve_serving_plan(
            replace(g4, draft=d_noskip), bundle.dtypes, chip, scen, opts
        )
        if mode == "mixed":
            m_s = {
                (
                    p.decode_pool.topology,
                    p.decode_pool.tp,
                    p.decode_pool.pp,
                    p.decode_pool.residual,
                ): (
                    p.effective_prefix_hit_rate,
                    p.est_ttft_ms,
                )
                for p in p_s.candidates
            }
            m_n = {
                (
                    p.decode_pool.topology,
                    p.decode_pool.tp,
                    p.decode_pool.pp,
                    p.decode_pool.residual,
                ): (
                    p.effective_prefix_hit_rate,
                    p.est_ttft_ms,
                )
                for p in p_n.candidates
            }
        else:
            m_s = {
                (r.pool.topology, r.pool.tp, r.pool.pp, r.pool.residual): (
                    r.effective_prefix_hit_rate,
                    r.ttft_ms,
                )
                for r in p_s.prefill_pools
            }
            m_n = {
                (r.pool.topology, r.pool.tp, r.pool.pp, r.pool.residual): (
                    r.effective_prefix_hit_rate,
                    r.ttft_ms,
                )
                for r in p_n.prefill_pools
            }
        shared = [
            k
            for k in set(m_s) & set(m_n)
            if m_s[k][0] is not None
            and m_n[k][0] is not None
            and abs(m_s[k][0] - m_n[k][0]) < _HIT_DIFF_TOL
        ]
        assert shared
        assert any(m_s[k][1] < m_n[k][1] - 0.5 for k in shared)
        if mode == "disagg":
            _assert_disagg_decode_and_candidate_skip_draft_gain(p_s, p_n)
            _assert_paired_eval_dec_for_hit_skips_draft(
                replace(g4, draft=d_skip), bundle.dtypes, chip, scen
            )


def test_draft_drops_mismatched_empirical_hull_and_clamps_active_experts() -> None:
    """Verify mismatched empirical hull drops on draft and active experts clamp."""
    chip = rf.CHIPS["tpu7x"]
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    geom = replace(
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
    )
    hull = occupancy.ExpertActivationModel(
        regime="empirical_hull",
        decode_token_grid=(1, 4, 16),
        decode_active_experts=(16.0, 16.0, 16.0),
        prefill_token_grid=(16, 128),
        prefill_active_experts=(16.0, 16.0),
    )
    assert occupancy.active_experts_envelope(
        hull,
        occupancy.ExpertDispatch(
            num_experts=128,
            experts_per_token=3,
            dispatched_tokens=1,
            ep_shards=1,
            is_prefill=False,
        ),
    ) == pytest.approx(3.0)
    fl = rf.spec_cycle_floor(
        geom,
        chip,
        rf.Parallel(tp=2, moe="ep", ep=2),
        rf.SpecShape(batch=1, context=1024, spec_k=3),
        rf.FloorOptions(dtypes=dt, activation_model=hull),
    )
    assert fl.hard_floor_s <= fl.envelope_floor_s <= fl.serial_estimate_s
    draft_moe = next(m for m in fl.modules if m.name == "draft_moe")
    assert draft_moe.envelope_hbm_bytes <= draft_moe.hbm_bytes


def test_fail_closed_primitive_allowlist_and_draft_auditing() -> None:
    """Verify primitive allowlist mutations and draft auditing guards fail closed."""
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
        mut = copy.deepcopy(base)
        target = mut["text_config"] if isinstance(mut.get("text_config"), dict) else mut
        assert isinstance(target, dict)
        target.update(extra)
        assert rf.audit_hf_config(mut).onboarding_tier != "tier0_ready"
        with pytest.raises(rf.UnsupportedArchitectureError):
            rf.from_hf_config(mut)

    draft_moe = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 2,
        "dspark_n_routed_experts": 32,
        "dspark_num_experts_per_tok": 4,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 0,
    }
    assert rf.geometry.config_has_routed_experts(draft_moe, is_draft=True)
    main_geom = rf.from_hf_config(glm_base)
    dt_comp = rf.dtypes_from_hf_config(glm_base, draft_config=draft_moe)
    assert dt_comp.w_mtp_dense == pytest.approx(BF16_BYTES)
    assert (dt_comp.draft_kv_dtype, dt_comp.draft_kv_source) == ("fp8", "arch_default")
    draft_zero = rf.from_hf_config(glm_base, draft_config=draft_moe).draft
    assert draft_zero is not None
    assert draft_zero.shared_inter == 0
    assert draft_layer_geometry(replace(main_geom, draft=draft_zero)).shared_inter == 0
    assert (
        draft_layer_geometry(
            replace(main_geom, draft=replace(draft_zero, shared_inter=None))
        ).shared_inter
        == main_geom.shared_inter
    )
    with pytest.raises((ValueError, TypeError), match="boolean"):
        rf.from_hf_config(
            glm_base, draft_config={**draft_moe, "skip_draft_kv_on_offload": "false"}
        )
    with pytest.raises(ValueError, match="Conflicting companion DSpark aux precision"):
        rf.dtypes_from_hf_config(
            glm_base,
            draft_config={
                **draft_moe,
                "dspark_aux_gemm_precision": "int8",
                "dspark_config": {"aux_gemm_precision": "fp8"},
            },
        )
    bogus = rf.audit_hf_config(glm_base, draft_config={**draft_moe, "bogus_flag": 1})
    assert bogus.onboarding_tier != "tier0_ready"
    assert "draft_config.bogus_flag" in bogus.unmapped_structural_keys


def test_minimax_shaped_dspark_companion_audit_tier0_ready() -> None:
    """Verify full MiniMax-shaped DSpark companion draft config audits tier0_ready."""
    main_cfg = _main_60l_6144h_config()
    draft_cfg = _minimax_shaped_dspark_draft_config()
    audit = rf.audit_hf_config(main_cfg, draft_config=draft_cfg)
    assert audit.onboarding_tier == "tier0_ready"
    assert audit.unmapped_structural_keys == ()
    assert audit.geometry is not None
    assert audit.geometry.draft is not None
    draft = audit.geometry.draft
    assert (draft.kind, draft.num_layers, draft.block_size, draft.markov_rank) == (
        "dspark",
        _MINIMAX_DRAFT_LAYERS,
        _MARKOV_SPEC_K,
        _MARKOV_RANK,
    )
    assert (draft.dense_inter, draft.head_dim, draft.fc_in_mult) == (
        _MINIMAX_DRAFT_FFN_HIDDEN,
        _MINIMAX_DRAFT_HEAD_DIM,
        _MINIMAX_DRAFT_LAYERS,
    )

    swa_cfg = copy.deepcopy(draft_cfg)
    assert isinstance(swa_cfg["text_config"], dict)
    swa_cfg["text_config"].pop("head_dim")
    swa_audit = rf.audit_hf_config(main_cfg, draft_config=swa_cfg)
    assert swa_audit.onboarding_tier == "tier0_ready"
    assert swa_audit.geometry is not None
    assert swa_audit.geometry.draft is not None
    assert swa_audit.geometry.draft.head_dim == _MINIMAX_DRAFT_HEAD_DIM


def test_minimax_dspark_companion_draft_fail_closed() -> None:
    """Verify unknown subconfig keys, unsupported flags, and bad scalars fail closed."""
    main_cfg = _main_60l_6144h_config()
    base_draft = _minimax_shaped_dspark_draft_config()

    for container in ("text_config", "root"):
        unk = copy.deepcopy(base_draft)
        holder = unk["text_config"] if container == "text_config" else unk
        assert isinstance(holder, dict)
        dspark_section = holder["dspark_config"]
        dflash_section = holder["dflash_config"]
        assert isinstance(dspark_section, dict)
        assert isinstance(dflash_section, dict)
        dspark_section["magic_flag"] = True
        dflash_section["extra_x"] = 42
        audit_unk = rf.audit_hf_config(main_cfg, draft_config=unk)
        assert audit_unk.onboarding_tier == "tier1_config_needed"
        assert (
            "draft_config.dspark_config.magic_flag"
            in audit_unk.unmapped_structural_keys
        )
        assert (
            "draft_config.dflash_config.extra_x" in audit_unk.unmapped_structural_keys
        )

    conflict = copy.deepcopy(base_draft)
    assert isinstance(conflict["dspark_config"], dict)
    conflict["dspark_config"]["markov_rank"] = 128
    assert (
        "draft_config.dspark_config.markov_rank"
        in rf.audit_hf_config(main_cfg, draft_config=conflict).unmapped_structural_keys
    )

    minimal: dict[str, object] = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 2,
        "dspark_use_dense_ffn": True,
        "dspark_ffn_hidden_size": 2048,
        "head_dim": _MINIMAX_DRAFT_HEAD_DIM,
    }
    unsupported: tuple[dict[str, object], ...] = (
        {"dspark_hybrid_context_fusion": True},
        {"dspark_config": {"hybrid_context_fusion": True}},
        {"dspark_markov_head_type": "custom"},
        {"markov_head_type": "custom"},
        {"dspark_config": {"markov_head_type": "custom"}},
        {"attn_output_gate": True},
        {"text_config": {"attn_output_gate": True}},
        {"attention_output_gate": True},
        {"output_gate_type": "sigmoid"},
        {"text_config": {"output_gate_type": "sigmoid"}},
        {"use_mtp": True},
        {"num_mtp_modules": 1},
        {"num_nextn_predict_layers": 1},
        {"num_reward_heads": 1},
        {"sparse_attention_config": {}},
        {"is_encoder_decoder": True},
        {"encoder_only": True},
        {"v_head_dim": 64},
        {"swa_head_dim": 64},
        {"swa_v_head_dim": 64},
        {"dflash_config": {"context_source": "all_layers"}},
    )
    for extra in unsupported:
        with pytest.raises(rf.UnsupportedArchitectureError):
            rf.from_hf_config(main_cfg, draft_config={**minimal, **extra})

    for enc_key in ("is_encoder_decoder", "encoder_only"):
        bad_main = {**main_cfg, enc_key: True}
        with pytest.raises(rf.UnsupportedArchitectureError):
            rf.from_hf_config(bad_main)
        assert rf.audit_hf_config(bad_main).onboarding_tier == "tier2_primitive_needed"

    for bad_extra, match in (
        (
            {"dspark_markov_head_type": "vanilla", "markov_head_type": "custom"},
            "Conflicting",
        ),
        ({"dflash_config": {"num_target_layers": 32}}, "num_target_layers"),
    ):
        with pytest.raises(ValueError, match=match):
            rf.from_hf_config(main_cfg, draft_config={**minimal, **bad_extra})

    for scalar_extra in (
        {"vocab_size": 0},
        {"max_position_embeddings": 0},
        {"tie_word_embeddings": "false"},
        {"enable_confidence_head": "true"},
        {"confidence_head_with_markov": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            rf.from_hf_config(main_cfg, draft_config={**minimal, **scalar_extra})


def test_pp_host_table_decode_draft_unpadded_le_scale_pp_stage_floor() -> None:
    """Verify PP decode draft modules attach only to last stage across residencies."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=MXFP4_BYTES, kv=FP8_BYTES)
    residencies: tuple[HostTableResidency, ...] = ("auto", "hbm", "host", "first")
    tol = 1.0 + _W2_DS_BOUND_REL_TOL

    for num_layers, pp in itertools.product(
        (_RED_CSA2_LAYERS, _W2_ODD_LAYERS), (_W2_PP2, _W2_PP4)
    ):
        geom = _dsv41_shaped_engram_dspark_geometry(num_layers=num_layers)
        par = rf.Parallel(
            tp=topo.num_cores // pp, pp=pp, ranks_per_chip=chip.cores_per_chip
        )
        pp_part = balanced_pp_partition(geom.num_layers, pp)
        for residency in residencies:
            dec_shape = rf.StepShape(
                batch=_W2_DS_BATCH,
                rows_per_seq=_W2_DS_SPEC_K + 1,
                context=_W2_DS_DEC_CTX,
                host_table_residency=residency,
            )
            unp_hbm, unp_mm, unp_vec, unp_load, unp_pcie = (
                unpadded_strict_resource_buckets_with_pcie(
                    geom,
                    chip,
                    par,
                    dec_shape,
                    UnpaddedFloorOptions(
                        dtypes=dt,
                        topology=topo,
                        spec_k=_W2_DS_SPEC_K,
                        zero_weights=False,
                    ),
                )
            )
            unp_coll = eval_link_subset_bound_s(unp_load, chip, topo)
            phys = scale_pp_stage_floor(
                geom,
                chip,
                par,
                (dec_shape, rf.FloorOptions(dtypes=dt, topology=topo)),
                pp_part,
                reduce="max",
                spec_k=_W2_DS_SPEC_K,
            )
            assert unp_hbm <= phys.hbm_bound_s * tol + _W2_DS_BOUND_ABS_TOL
            assert unp_mm <= phys.matmul_bound_s * tol + _W2_DS_BOUND_ABS_TOL
            assert unp_vec <= phys.vector_bound_s * tol + _W2_DS_BOUND_ABS_TOL
            assert unp_coll <= phys.coll_bound_s * tol + _W2_DS_BOUND_ABS_TOL
            assert unp_pcie <= phys.pcie_s * tol + _W2_DS_BOUND_ABS_TOL
            assert (
                max(unp_hbm, unp_mm, unp_vec, unp_coll, unp_pcie)
                <= phys.hard_floor_s * tol + _W2_DS_BOUND_ABS_TOL
            )

    geom_40 = _dsv41_shaped_engram_dspark_geometry(num_layers=_RED_CSA2_LAYERS)
    par_pp2 = rf.Parallel(
        tp=topo.num_cores // _W2_PP2, pp=_W2_PP2, ranks_per_chip=chip.cores_per_chip
    )
    dec_host = rf.StepShape(
        batch=_W2_DS_BATCH,
        rows_per_seq=_W2_DS_SPEC_K + 1,
        context=_W2_DS_DEC_CTX,
        host_table_residency="host",
    )
    opts_z = UnpaddedFloorOptions(
        dtypes=dt, topology=topo, spec_k=_W2_DS_SPEC_K, zero_weights=True
    )
    mods_last, zero_last, _, _ = _eval_unpadded_modules(
        geom_40, chip, par_pp2, dec_host, opts_z
    )
    assert any(m.name.startswith("draft_") for m in mods_last)
    assert any(k.startswith("draft_") for k in zero_last)

    base_tbl = geom_40.host_tables[0]
    heavy_tbl = replace(
        base_tbl,
        h2d_bytes_per_tok=base_tbl.h2d_bytes_per_tok * _W2_HEAVY_TABLE_SCALE,
        h2d_elems_per_tok=base_tbl.h2d_elems_per_tok * _W2_HEAVY_TABLE_SCALE,
    )
    mods_s0, zero_s0, _, _ = _eval_unpadded_modules(
        replace(geom_40, host_tables=(heavy_tbl,)), chip, par_pp2, dec_host, opts_z
    )
    assert any(m.name.startswith("host_table_") for m in mods_s0)
    assert not any(m.name.startswith("draft_") for m in mods_s0)
    assert not any(k.startswith("draft_") for k in zero_s0)


@pytest.mark.parametrize("physical_kv_layout", [False, True])
def test_kv_capacity_respects_physical_kv_layout_parametrized(
    *,
    physical_kv_layout: bool,
) -> None:
    """Verify KvFitInput threads physical_kv_layout across False and True."""
    chip = rf.CHIPS["tpu7x"]
    geom = _minimax_shaped_msa_dspark_geometry()
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=FP8_BYTES, w_aux=BF16_BYTES, kv=FP8_BYTES
    )
    par = rf.Parallel(tp=8)
    b_kv, fix_kv = memory.kv_bytes_per_core_parts(
        geom,
        dt,
        par,
        _W2_MINIMAX_CTX,
        physical=physical_kv_layout,
        include_mtp_kv=True,
        chip=chip,
    )
    w_base = rf.hbm_footprint_per_core_bytes(
        geom,
        dt,
        par,
        rf.SeqKvLayout(0, 0, physical_kv_layout=physical_kv_layout),
        chip=chip,
    )
    kv_fit = rf.KvFitInput(
        working_set_batch=1,
        ctx_full=_W2_MINIMAX_CTX,
        hbm_limit_b=chip.hbm_bytes,
        w_base_b=w_base,
        b_kv_phys_core=b_kv,
        offload_b_per_core=_W2_OFFLOAD_BUDGET_B,
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=fix_kv,
        include_mtp_kv=True,
        physical_kv_layout=physical_kv_layout,
    )
    lin_off, fix_off = memory.kv_bytes_per_core_parts(
        geom,
        dt,
        par,
        _W2_MINIMAX_CTX,
        physical=physical_kv_layout,
        include_mtp_kv=True,
        chip=chip,
        kv_offload_enabled=True,
    )
    assert memory.kv_capacity_and_hit_rate(geom, dt, par, 1, kv_fit, chip=chip) == (
        pytest.approx(
            memory.kv_capacity_and_hit_rate(
                geom,
                dt,
                par,
                1,
                replace(
                    kv_fit,
                    offload_kv_per_tok_bytes=lin_off,
                    offload_fixed_kv_per_seq_bytes=fix_off,
                ),
                chip=chip,
            )
        )
    )


@pytest.mark.parametrize("pure_swa_trunk", [False, True])
def test_minimax_dspark_offload_kv_fit_no_2x_oversubtraction(
    *,
    pure_swa_trunk: bool,
) -> None:
    """Verify default physical_kv_layout=False avoids 2x padded draft subtraction."""
    chip = rf.CHIPS["tpu7x"]
    dt = rf.Dtypes(
        w_dense=FP8_BYTES, w_expert=FP8_BYTES, w_aux=BF16_BYTES, kv=FP8_BYTES
    )
    par_pp1, par_pp2 = rf.Parallel(tp=8, pp=1), rf.Parallel(tp=8, pp=_W2_PP2)
    pp2_part = balanced_pp_partition(_W2_MINIMAX_LAYERS, _W2_PP2)
    geom = _minimax_shaped_msa_dspark_geometry(
        pure_swa_trunk=pure_swa_trunk,
        draft_layer_kind="sliding_attention" if pure_swa_trunk else "full_attention",
        draft_sliding_window=_W2_MINIMAX_SWA if pure_swa_trunk else 0,
    )
    draft_geom = draft_layer_geometry(geom)
    d_dt = modules.draft_kv_dtypes(geom, dt)
    d_par = modules.draft_parallel_for_geometry(draft_geom, par_pp1)
    d_log = memory.kv_bytes_per_core_parts(
        draft_geom, d_dt, d_par, _W2_MINIMAX_CTX, physical=False, chip=chip
    )
    d_pad = memory.kv_bytes_per_core_parts(
        draft_geom, d_dt, d_par, _W2_MINIMAX_CTX, physical=True, chip=chip
    )
    idx = 1 if pure_swa_trunk else 0
    assert d_pad[idx] == pytest.approx(_W2_TWO * d_log[idx])

    stage_parts = pp_stage_memory_parts(
        geom, dt, par_pp2, (pp2_part, _W2_MINIMAX_CTX), include_mtp_kv=True, chip=chip
    )
    hbm_lim = (
        max(p[0] for p in stage_parts) + _W2_CONSTRAINED_HBM_SLACK_B
        if pure_swa_trunk
        else chip.hbm_bytes
    )
    offload_b = _W2_CONSTRAINED_OFFLOAD_B if pure_swa_trunk else _W2_OFFLOAD_BUDGET_B
    fit_pp2 = rf.KvFitInput(
        working_set_batch=_W2_MINIMAX_BATCH if pure_swa_trunk else 1,
        ctx_full=_W2_MINIMAX_CTX,
        hbm_limit_b=hbm_lim,
        w_base_b=stage_parts[-1][0]
        if pure_swa_trunk
        else max(p[0] for p in stage_parts),
        b_kv_phys_core=stage_parts[-1][2],
        offload_b_per_core=offload_b,
        prefix_hit_rate=0.5,
        kv_working_set_turns=1.0,
        fixed_kv_per_seq_bytes=stage_parts[-1][3],
        stage_memory_parts=stage_parts,
        include_mtp_kv=True,
    )
    assert fit_pp2.physical_kv_layout is False
    cap_actual, hit_actual = memory.kv_capacity_and_hit_rate(
        geom, dt, par_pp2, 1, fit_pp2, chip=chip
    )
    exp_cap = min(
        (
            max(0.0, hbm_lim - w_s - st_s - (fix_s if not pure_swa_trunk else 0.0))
            / (fix_s if pure_swa_trunk else kv_s)
            + offload_b
            / (
                (fix_s if pure_swa_trunk else kv_s)
                - (d_log[idx] if s_idx == 1 else 0.0)
            )
        )
        for s_idx, (w_s, st_s, kv_s, fix_s) in enumerate(stage_parts)
    )
    if pure_swa_trunk:
        assert hit_actual == pytest.approx(
            0.5 * min(1.0, exp_cap / float(_W2_MINIMAX_BATCH))
        )
    else:
        assert cap_actual == pytest.approx(exp_cap)


_DISAGG_TTFT_GAIN_MS = 0.5
_TARGET_GLOBAL_HD = 512
_TARGET_ROUTED_HIDDEN = 2048
_DSPARK_NESTED_EXPERTS = 64
_DSPARK_NESTED_TOP_K = 4
_DSPARK_NESTED_MOE_INTER = 1024
_MAX_CLAMP_GRID_TP = 32


def _assert_disagg_decode_and_candidate_skip_draft_gain(
    plan_skip: rf.ServingPlan, plan_noskip: rf.ServingPlan
) -> None:
    """Assert disagg decode pools gain rate and paired candidates lose TTFT."""
    dec_s = {
        (r.pool.topology, r.pool.tp, r.pool.pp, r.pool.residual): (
            r.effective_prefix_hit_rate,
            r.request_rate_per_instance,
        )
        for r in plan_skip.decode_pools
    }
    dec_n = {
        (r.pool.topology, r.pool.tp, r.pool.pp, r.pool.residual): (
            r.effective_prefix_hit_rate,
            r.request_rate_per_instance,
        )
        for r in plan_noskip.decode_pools
    }
    matched_dec = [
        key
        for key in set(dec_s) & set(dec_n)
        if dec_s[key][0] is not None
        and dec_n[key][0] is not None
        and abs(dec_s[key][0] - dec_n[key][0]) < _HIT_DIFF_TOL
    ]
    assert matched_dec
    assert any(dec_s[key][1] > dec_n[key][1] for key in matched_dec)

    def _pair_key(pt: rf.ParetoPoint) -> tuple[object, ...]:
        """Return structural identity key for a disagg candidate pair."""
        pref = pt.prefill_pool
        dec = pt.decode_pool
        return (
            pref.topology if pref else None,
            pref.tp if pref else None,
            pref.pp if pref else None,
            pref.residual if pref else None,
            pref.instances if pref else None,
            dec.topology,
            dec.tp,
            dec.pp,
            dec.residual,
            dec.instances,
        )

    cand_s = {
        _pair_key(pt): (pt.effective_prefix_hit_rate, pt.est_ttft_ms)
        for pt in plan_skip.candidates
    }
    cand_n = {
        _pair_key(pt): (pt.effective_prefix_hit_rate, pt.est_ttft_ms)
        for pt in plan_noskip.candidates
    }
    matched_cand = [
        key
        for key in set(cand_s) & set(cand_n)
        if cand_s[key][0] is not None
        and cand_n[key][0] is not None
        and abs(cand_s[key][0] - cand_n[key][0]) < _HIT_DIFF_TOL
    ]
    assert matched_cand
    assert any(
        cand_s[key][1] < cand_n[key][1] - _DISAGG_TTFT_GAIN_MS for key in matched_cand
    )


def _assert_paired_eval_dec_for_hit_skips_draft(
    geom: rf.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    scen: rf.TrafficScenario,
) -> None:
    """Assert paired _eval_dec_for_hit charges offload_kv_bytes_per_tok, not full KV."""
    topo = rf.TOPOLOGIES["2x2x1"]
    par = rf.Parallel(tp=2, dp=2, pp=1, ranks_per_chip=chip.cores_per_chip)
    ctx = _solve_ctx_for_test(geom, dtypes, chip, scen)
    prof = _decode_capacity_profile(ctx, par)
    assert prof.offload_kv_bytes_core < prof.kv_bytes_core
    offload_b = float(256 * (1 << 30))
    dec_skip = _DisaggDecodeState(
        topology=topo,
        parallel=par,
        w_base_b=float(chip.hbm_bytes) * 0.999,
        b_hbm_max=16,
        kv_bytes_per_tok=prof.kv_bytes_core,
        physical_batch_cap=16,
        offload_b_per_core=offload_b,
        fixed_kv_per_seq_b=prof.fixed_kv_per_seq_b,
        offload_kv_bytes_per_tok=prof.offload_kv_bytes_core,
        offload_fixed_kv_per_seq_b=prof.offload_fixed_kv_per_seq_b,
    )
    dec_full = replace(
        dec_skip,
        offload_kv_bytes_per_tok=prof.kv_bytes_core,
        offload_fixed_kv_per_seq_b=prof.fixed_kv_per_seq_b,
    )
    pref = _PrefillOption(
        topology=topo,
        parallel=par,
        ttft_ms=10.0,
        floor_ttft_ms=10.0,
        envelope_ttft_ms=10.0,
        rate_p=100.0,
        hbm_bd=rf.HbmBreakdown(0.0, 0.0, 0.0, 0.0),
        binding="matmul",
    )
    target = _DisaggRatioTarget(
        concurrency=16, prefill_instances=1, decode_instances=1, total_chips=8
    )
    _, hit_skip, pcie_skip, _ = _eval_decode_offload_timing(
        ctx, dec_skip, (16, 4, 2, 8), disagg_opts=(False, pref, target)
    )
    _, hit_full, pcie_full, _ = _eval_decode_offload_timing(
        ctx, dec_full, (16, 4, 2, 8), disagg_opts=(False, pref, target)
    )
    assert hit_skip == pytest.approx(hit_full)
    assert pcie_skip < pcie_full


def test_companion_draft_does_not_inherit_target_only_fields() -> None:
    """Verify companion drafts drop target-only fields while inline MTP keeps gate."""
    gated_cfg = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    gated_text = gated_cfg["text_config"]
    assert isinstance(gated_text, dict)
    gated_text["global_head_dim"] = _TARGET_GLOBAL_HD
    gated_text["routed_expert_hidden_size"] = _TARGET_ROUTED_HIDDEN
    ungated_cfg = copy.deepcopy(gated_cfg)
    ungated_text = ungated_cfg["text_config"]
    assert isinstance(ungated_text, dict)
    ungated_text["attn_output_gate"] = False
    ungated_text.pop("attention_output_gate", None)
    ungated_text["global_head_dim"] = 0
    ungated_text["routed_expert_hidden_size"] = 0
    draft_cfg: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 2,
        "head_dim": 128,
        "dspark_n_routed_experts": 8,
        "dspark_num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
    }
    geom_gated = rf.from_hf_config(gated_cfg, draft_config=draft_cfg)
    geom_ungated = rf.from_hf_config(ungated_cfg, draft_config=draft_cfg)
    assert geom_gated.attn_output_gate is True
    assert geom_gated.global_head_dim == _TARGET_GLOBAL_HD
    assert geom_gated.routed_expert_hidden == _TARGET_ROUTED_HIDDEN
    assert geom_gated.draft is not None
    assert geom_gated.draft.attn_output_gate is False
    dg_gated = draft_layer_geometry(geom_gated)
    dg_ungated = draft_layer_geometry(geom_ungated)
    assert dg_gated.attn_output_gate is False
    assert dg_gated.global_head_dim == 0
    assert dg_gated.routed_expert_hidden == 0
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    par = rf.Parallel(tp=2)
    assert memory.compute_w_attn(
        dg_gated, dt, par, rf.count_layer_types(dg_gated)
    ) == pytest.approx(
        memory.compute_w_attn(dg_ungated, dt, par, rf.count_layer_types(dg_ungated))
    )
    assert memory.compute_w_ffn(dg_gated, dt, par) == pytest.approx(
        memory.compute_w_ffn(dg_ungated, dt, par)
    )
    inline_mtp = DraftSpec(kind="mtp", num_layers=1, layer_kind="full_attention")
    dg_mtp = draft_layer_geometry(replace(geom_gated, draft=inline_mtp))
    assert dg_mtp.attn_output_gate is True
    assert dg_mtp.global_head_dim == 0
    assert dg_mtp.routed_expert_hidden == 0


def _assert_draft_tp_clamped_case(
    geom: rf.ModelGeometry,
    draft_geom: rf.ModelGeometry,
    target_tp: int,
    chip: rf.ChipSpec,
    dt: rf.Dtypes,
) -> None:
    """Verify draft_parallel_for_geometry and draft readers clamp TP cleanly."""
    par = rf.Parallel(tp=target_tp, residual="sp" if target_tp > 1 else "replicated")
    d_par = modules.draft_parallel_for_geometry(draft_geom, par)
    expected_tp = max(
        cand
        for cand in range(1, target_tp + 1)
        if target_tp % cand == 0 and rf.is_valid_head_tp(draft_geom, cand)
    )
    assert d_par.tp == expected_tp
    assert rf.is_valid_head_tp(draft_geom, d_par.tp)
    if expected_tp == 1:
        assert d_par.residual == "replicated"
    if rf.is_valid_head_tp(draft_geom, target_tp):
        assert d_par.tp == target_tp
    assert memory._compute_w_mtp(geom, dt, par, (0.0, 0.0)) == pytest.approx(
        memory._compute_w_mtp(geom, dt, d_par, (0.0, 0.0))
    )
    assert draft_fc_module(
        geom, par, (4.0, 2), dt, chip=chip
    ).hbm_bytes == pytest.approx(
        draft_fc_module(geom, d_par, (4.0, 2), dt, chip=chip).hbm_bytes
    )
    mk_par = draft_markov_module(geom, par, (4, 2), dt, chip=chip)
    mk_clamped = draft_markov_module(geom, d_par, (4, 2), dt, chip=chip)
    assert mk_par is not None
    assert mk_clamped is not None
    assert mk_par.hbm_bytes == pytest.approx(mk_clamped.hbm_bytes)
    spec = rf.SpecShape(batch=4, context=512, spec_k=2)
    mods_par = build_spec_draft_modules(
        geom, chip, par, spec, rf.FloorOptions(dtypes=dt)
    )
    mods_clamped = build_spec_draft_modules(
        geom, chip, d_par, spec, rf.FloorOptions(dtypes=dt)
    )
    assert sum(m.hbm_bytes for m in mods_par) == pytest.approx(
        sum(m.hbm_bytes for m in mods_clamped)
    )
    if rf.is_valid_head_tp(geom, target_tp):
        rf.spec_cycle_floor(geom, chip, par, spec, rf.FloorOptions(dtypes=dt))
        unpadded_strict_resource_buckets_with_pcie(
            geom,
            chip,
            par,
            rf.StepShape(batch=4, rows_per_seq=3, context=512),
            UnpaddedFloorOptions(dtypes=dt, spec_k=2),
        )


def test_draft_heads_below_target_tp_are_clamped() -> None:
    """Verify D1 draft TP clamping across head/TP grid and legacy inline MTP."""
    chip = rf.CHIPS["tpu7x"]
    dt = rf.Dtypes(w_dense=FP8_BYTES, w_expert=FP8_BYTES, kv=FP8_BYTES)
    base = rf.ModelGeometry(
        hidden=2048,
        num_layers=2,
        layer_types=("full_attention", "full_attention"),
        num_heads=64,
        num_kv_heads=8,
        head_dim=64,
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
        dense_inter=1024,
        vocab=16384,
        mtp_layers=0,
        ffn_kinds=("dense", "dense"),
    )
    for draft_heads in (8, 16, 24, 32, 64):
        draft = DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="full_attention",
            dense_inter=512,
            num_heads=draft_heads,
            num_kv_heads=8,
            head_dim=64,
            fc_in_mult=2,
            markov_rank=64,
        )
        geom = replace(base, draft=draft)
        draft_geom = draft_layer_geometry(geom)
        for target_tp in range(1, _MAX_CLAMP_GRID_TP + 1):
            _assert_draft_tp_clamped_case(geom, draft_geom, target_tp, chip, dt)
    legacy = replace(base, num_heads=8, num_kv_heads=8, mtp_layers=2)
    par16 = rf.Parallel(tp=16, pp=2)
    par8 = rf.Parallel(tp=8, pp=1)
    ffn16 = memory.compute_w_ffn(legacy, dt, par16)
    ffn8 = memory.compute_w_ffn(legacy, dt, par8)
    assert memory._compute_w_mtp(legacy, dt, par16, ffn16) == pytest.approx(
        memory._compute_w_mtp(legacy, dt, par8, ffn8)
    )
    kv16_on = memory.kv_bytes_per_core_parts(
        legacy, dt, par16, 512, include_mtp_kv=True
    )[0]
    kv16_off = memory.kv_bytes_per_core_parts(
        legacy, dt, par16, 512, include_mtp_kv=False
    )[0]
    kv8_on = memory.kv_bytes_per_core_parts(legacy, dt, par8, 512, include_mtp_kv=True)[
        0
    ]
    kv8_off = memory.kv_bytes_per_core_parts(
        legacy, dt, par8, 512, include_mtp_kv=False
    )[0]
    assert kv16_on > kv16_off
    assert (kv16_on - kv16_off) == pytest.approx(kv8_on - kv8_off)
    assert rf.is_valid_head_tp is modules.is_valid_head_tp


def test_expert_dtype_flag_reports_only_real_repricing() -> None:
    """Verify --expert-weight-dtype logs diff/flag only when draft expert changed."""
    qwen_cfg = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    qwen_text = qwen_cfg["text_config"]
    assert isinstance(qwen_text, dict)
    qwen_cfg.pop("quantization_config", None)
    qwen_text["quantization_config"] = {"quant_method": "fp8"}
    draft_bf16: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 1,
        "dtype": "bfloat16",
        "dspark_n_routed_experts": 16,
        "dspark_num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
    }
    parser = cli.build_parser()
    args_fp8 = parser.parse_args(
        ["solve", "--config", "dummy.json", "--expert-weight-dtype", "fp8"]
    )
    dt_narrow = cli.resolve_dtypes_from_args(
        args_fp8, qwen_cfg, draft_config=draft_bf16
    )
    assert dt_narrow.w_mtp_expert == pytest.approx(BF16_BYTES)
    assert dt_narrow.w_mtp_expert_dtype == "bfloat16"
    assert dt_narrow.w_expert_source != "flag"
    assert not any(
        diff.field == "w_mtp_expert_dtype" for diff in dt_narrow.hf_config_diffs
    )

    bf16_main = copy.deepcopy(qwen_cfg)
    assert isinstance(bf16_main["text_config"], dict)
    bf16_main["text_config"].pop("quantization_config", None)
    draft_fp8 = {**draft_bf16, "quantization_config": {"quant_method": "fp8"}}
    args_bf16 = parser.parse_args(
        ["solve", "--config", "dummy.json", "--expert-weight-dtype", "bf16"]
    )
    dt_wide = cli.resolve_dtypes_from_args(args_bf16, bf16_main, draft_config=draft_fp8)
    assert dt_wide.w_mtp_expert is None
    assert dt_wide.w_mtp_expert_dtype is None
    assert dt_wide.w_expert_source == "flag"
    assert any(diff.field == "w_mtp_expert_dtype" for diff in dt_wide.hf_config_diffs)


def test_dspark_unprefixed_moe_keys_parse_from_dspark_config() -> None:
    """Verify unprefixed MoE keys read from dspark_config, not target text_config."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    nested_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 1,
        "dspark_config": {
            "n_routed_experts": _DSPARK_NESTED_EXPERTS,
            "num_experts_per_tok": _DSPARK_NESTED_TOP_K,
            "moe_intermediate_size": _DSPARK_NESTED_MOE_INTER,
        },
    }
    geom_moe = rf.from_hf_config(base_cfg, draft_config=nested_draft)
    assert geom_moe.draft is not None
    assert (
        geom_moe.draft.num_experts,
        geom_moe.draft.top_k,
        geom_moe.draft.moe_inter,
    ) == (_DSPARK_NESTED_EXPERTS, _DSPARK_NESTED_TOP_K, _DSPARK_NESTED_MOE_INTER)
    assert rf_geometry.config_has_routed_experts(nested_draft, is_draft=True) is True

    dense_draft: dict[str, object] = {
        "architectures": ["DSparkDraftModel"],
        "num_hidden_layers": 1,
        "dspark_ffn_hidden_size": 2048,
        "text_config": {"num_experts_per_tok": _DSPARK_NESTED_TOP_K},
    }
    geom_dense = rf.from_hf_config(base_cfg, draft_config=dense_draft)
    assert geom_dense.draft is not None
    assert (geom_dense.draft.num_experts, geom_dense.draft.top_k) == (0, 0)
    assert rf_geometry.config_has_routed_experts(dense_draft, is_draft=True) is False


def test_draft_kv_dtype_resolvers_agree() -> None:
    """Verify geometry, loader, CLI, and DFlash allowlist share draft_kv_dtype logic."""
    assert "draft_kv_dtype" in hf_loader._KNOWN_DFLASH_CONFIG_KEYS
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    dflash_draft: dict[str, object] = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 1,
        "dflash_config": {"draft_kv_dtype": "bf16"},
    }
    geom = rf.from_hf_config(base_cfg, draft_config=dflash_draft)
    dt = rf.dtypes_from_hf_config(base_cfg, draft_config=dflash_draft)
    assert geom.draft is not None
    assert geom.draft.draft_kv_dtype == "bf16"
    assert (dt.draft_kv_dtype, dt.draft_kv_source) == ("bf16", "draft_config")

    target_override = copy.deepcopy(base_cfg)
    assert isinstance(target_override["text_config"], dict)
    target_override["text_config"]["draft_kv_dtype"] = "bf16"
    plain_draft: dict[str, object] = {
        "architectures": ["DSparkMiniMaxDraftModel"],
        "num_hidden_layers": 1,
    }
    geom_t = rf.from_hf_config(target_override, draft_config=plain_draft)
    dt_t = rf.dtypes_from_hf_config(target_override, draft_config=plain_draft)
    assert geom_t.draft is not None
    assert geom_t.draft.draft_kv_dtype == "bf16"
    assert (dt_t.draft_kv_dtype, dt_t.draft_kv_source) == ("bf16", "draft_config")

    nested_draft: dict[str, object] = {
        "text_config": {"dflash_config": {"draft_kv_dtype": "bf16"}}
    }
    args = cli.build_parser().parse_args(["solve", "--config", "dummy.json"])
    dt_cli = cli.resolve_dtypes_from_args(
        args, None, geometry=geom, draft_config=nested_draft
    )
    assert dt_cli.draft_kv_source == "draft_config"
    assert rf_geometry.resolve_draft_kv_dtype(
        rf_geometry._draft_kv_lookup_scopes(dflash_draft), ("DSparkMiniMaxDraftModel",)
    ) == ("bf16", "draft_config")


def test_offload_pcie_read_requires_offload_fields() -> None:
    """Verify _offload_pcie_read_s raises when skip-draft offload fields are None."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    par = rf.Parallel(tp=1)
    dt = rf.Dtypes(w_dense=FP8_BYTES, kv=FP8_BYTES)
    geom = replace(
        _base_msa_geometry(),
        sparse_attn=None,
        layer_types=("gqa",) * 4,
        draft=DraftSpec(
            kind="dspark",
            num_layers=1,
            layer_kind="full_attention",
            dense_inter=512,
            skip_draft_kv_on_offload=True,
        ),
    )
    scen = make_scenario(
        "offload-fields-req",
        isl=2048,
        osl=64,
        prefix_hit_rate=0.5,
        accept_len=2.0,
        spec_tokens=1,
        concurrencies=(4,),
        kv_offload_gb=64.0,
    )
    ctx = _solve_ctx_for_test(geom, dt, chip, scen)
    pool_spec = _DisaggDecodeState(
        topology=topo,
        parallel=par,
        w_base_b=1.0,
        b_hbm_max=8,
        kv_bytes_per_tok=1024.0,
        physical_batch_cap=8,
        offload_b_per_core=1024.0,
        offload_kv_bytes_per_tok=None,
        offload_fixed_kv_per_seq_b=0.0,
    )
    with pytest.raises(ValueError, match="offload_kv_bytes_per_tok"):
        _offload_pcie_read_s(ctx, par, (4, 4, 2048), pool_spec, (1024.0, 0.5))
    missing_fixed = replace(
        pool_spec, offload_kv_bytes_per_tok=512.0, offload_fixed_kv_per_seq_b=None
    )
    with pytest.raises(ValueError, match="offload_fixed_kv_per_seq_b"):
        _offload_pcie_read_s(ctx, par, (4, 4, 2048), missing_fixed, (1024.0, 0.5))


def test_mtp_zero_top_level_vs_nonzero_nested_raises() -> None:
    """Verify top-level mtp_num_hidden_layers=0 conflicts with nested mtp > 0."""
    conflict_scopes = ({"mtp_num_hidden_layers": 0, "mtp": {"num_hidden_layers": 1}},)
    with pytest.raises(ValueError, match=r"Conflicting mtp\.num_hidden_layers"):
        rf_geometry._resolve_mtp_draft_spec(conflict_scopes, 0, None, (0, 0, 0, 0, 512))
    zero_scopes = ({"mtp_num_hidden_layers": 0, "mtp": {"num_hidden_layers": 0}},)
    assert (
        rf_geometry._resolve_mtp_draft_spec(zero_scopes, 0, None, (0, 0, 0, 0, 512))
        is None
    )
    one_scopes = ({"mtp_num_hidden_layers": 1, "mtp": {"num_hidden_layers": 1}},)
    spec = rf_geometry._resolve_mtp_draft_spec(one_scopes, 1, None, (0, 0, 0, 0, 512))
    assert spec is not None
    assert spec.num_layers == 1
