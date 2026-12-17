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
"""Onboarding audit, key-tracker, param-count, PP memory, and doc tests."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import re
from collections.abc import Mapping
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.roofline import render_docs_tables
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    load_locked_config,
    override_locked_config,
    run_cli_json,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    INSPECT_SCHEMA,
    SUPPORTED_MODELS,
    ChipOverrides,
    ChipSpec,
    ConfigAudit,
    Dtypes,
    FloorOptions,
    HfConfigDiff,
    KeyTracker,
    ModelGeometry,
    ModelSpec,
    Parallel,
    ParamBreakdown,
    SeqKvLayout,
    SliceTopology,
    SpecShape,
    audit_hf_config,
    cli,
    count_layer_types,
    dtypes_from_hf_config,
    from_hf_config,
    host_table_hbm_fraction,
    load_hf_config_with_identity,
    param_counts,
    pass_costs,
    pp_stage_layer_scale,
    resolve_model_identity,
    scale_pp_stage_floor,
    spec_cycle_floor,
    supports,
)
from vllm_torchtpu.roofline.chips import chip_catalog, from_jax
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    FP8_BYTES,
    GLU_MATMUL_COUNT,
    INT8_BYTES,
    NON_GATED_MATMUL_COUNT,
    NVFP4_BYTES,
    UNIT_GIGA,
    VALID_CHIP_PROVENANCE,
)
from vllm_torchtpu.roofline.geometry import (
    UnsupportedArchitectureError,
    _from_hf_config_dry_run,
)
from vllm_torchtpu.roofline.hf_loader import _is_mtp_ignored_entry
from vllm_torchtpu.roofline.memory import (
    compute_w_attn,
    compute_w_ffn,
    compute_w_rec,
    hbm_breakdown_per_core_bytes,
)
from vllm_torchtpu.roofline.modules import (
    StepShape,
    kv_bytes_per_token_per_layer,
    resolve_mtp_dtypes,
)
from vllm_torchtpu.roofline.solver import is_valid_gdn_degree

if TYPE_CHECKING:
    from collections.abc import Callable

_KDA_EXPECTED_LAYERS = 6
_KDA_EXPECTED_GQA = 2
_KDA_VALID_TP = 8
_KDA_SUB_TP = 4
_KDA_PAIR_TP = 2
_KDA_BAD_DIV_TP = 3
_KDA_OVER_HEADS_TP = 16
_INVALID_FFN_MATRICES = 4
_EIGHT_LAYER_COUNT = 8
_FOUR_LAYER_COUNT = 4
_THREE_LAYER_COUNT = 3
_TWO_LAYER_COUNT = 2
_CONTEXT_1024 = 1024
_PP_FOUR = 4
_TP_EIGHT = 8
_EXPECTED_LOCKED_MODELS = 7


def _mla_dense_8layer_cfg() -> dict[str, object]:
    """Build an 8-layer MLA+DSA-capable dense config for layer-routing tests."""
    return {
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": 1024,
        "num_hidden_layers": _EIGHT_LAYER_COUNT,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "index_n_heads": 8,
        "index_head_dim": 64,
        "index_topk": 256,
        "intermediate_size": 2048,
        "vocab_size": 32000,
    }


def test_memory_pp_worst_stage_head_mtp_and_replicated_dsa_indexer() -> None:
    """Verify PP>1 keeps whole head and MTP weights on the worst stage."""
    q35_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    q35_geom = q35_bundle.geometry
    q35_dtypes = q35_bundle.dtypes
    pp1_par = Parallel(tp=1, pp=1)
    pp4_par = Parallel(tp=1, pp=_PP_FOUR)
    hbm_pp1 = hbm_breakdown_per_core_bytes(
        q35_geom, q35_dtypes, pp1_par, SeqKvLayout(0, 0)
    )
    hbm_pp4 = hbm_breakdown_per_core_bytes(
        q35_geom, q35_dtypes, pp4_par, SeqKvLayout(0, 0)
    )
    q35_counts = count_layer_types(q35_geom)
    trunk_pp1 = (
        compute_w_attn(q35_geom, q35_dtypes, pp1_par, q35_counts)
        + compute_w_rec(q35_geom, q35_dtypes, pp1_par, q35_counts)
        + compute_w_ffn(q35_geom, q35_dtypes, pp1_par)[0]
    )
    head_plus_mtp_pp1 = hbm_pp1.weights - trunk_pp1
    emb_bytes = float(q35_geom.vocab * q35_geom.hidden) * q35_dtypes.w_aux
    last_stage_head_mtp = head_plus_mtp_pp1 - emb_bytes
    stage_scale = pp_stage_layer_scale(q35_geom.num_layers, _PP_FOUR)
    expected_pp4_weights = stage_scale * trunk_pp1 + max(emb_bytes, last_stage_head_mtp)
    assert hbm_pp4.weights == pytest.approx(expected_pp4_weights, rel=1e-9)
    assert hbm_pp4.weights > hbm_pp1.weights / float(_PP_FOUR)


def test_partial_dsa_layers_and_kda_without_kimi_name() -> None:
    """Verify partial DSA KV/weight accounting and non-substring KDA checks."""
    base_mla = _mla_dense_8layer_cfg()
    geom_partial = from_hf_config({**base_mla, "dsa_layers": [0, 1, 2, 3]})
    geom_indexer = from_hf_config({**base_mla, "indexer_layers": [4, 5, 6, 7]})
    geom_full_dsa = from_hf_config(base_mla)

    counts_partial = count_layer_types(geom_partial)
    counts_indexer = count_layer_types(geom_indexer)
    counts_full = count_layer_types(geom_full_dsa)
    assert (counts_partial.mla, counts_partial.dsa) == (
        _EIGHT_LAYER_COUNT,
        _FOUR_LAYER_COUNT,
    )
    assert (counts_indexer.mla, counts_indexer.dsa) == (
        _EIGHT_LAYER_COUNT,
        _FOUR_LAYER_COUNT,
    )
    assert (counts_full.mla, counts_full.dsa) == (
        _EIGHT_LAYER_COUNT,
        _EIGHT_LAYER_COUNT,
    )

    dtypes = Dtypes(kv=1.0)
    parallel = Parallel(tp=1)
    layout = SeqKvLayout(seqs_per_dp=_TWO_LAYER_COUNT, context=_CONTEXT_1024)
    hbm_partial = hbm_breakdown_per_core_bytes(geom_partial, dtypes, parallel, layout)
    hbm_full = hbm_breakdown_per_core_bytes(geom_full_dsa, dtypes, parallel, layout)
    mla_only_b = kv_bytes_per_token_per_layer(
        geom_partial, dtypes, parallel, "mla", physical=layout.physical_kv_layout
    )
    dsa_b = kv_bytes_per_token_per_layer(
        geom_partial, dtypes, parallel, "dsa", physical=layout.physical_kv_layout
    )
    assert hbm_partial.kv < hbm_full.kv
    assert hbm_full.kv - hbm_partial.kv == pytest.approx(
        float(_FOUR_LAYER_COUNT * _TWO_LAYER_COUNT * _CONTEXT_1024)
        * (dsa_b - mla_only_b)
    )

    attn_costs = {
        module.name: module.hbm_bytes
        for module in pass_costs(
            geom_partial, parallel, StepShape(batch=1, context=0), dtypes
        )
        if module.name in ("mla", "dsa")
    }
    expected_attn_bytes = compute_w_attn(geom_partial, dtypes, parallel, counts_partial)
    assert set(attn_costs) == {"mla", "dsa"}
    assert sum(attn_costs.values()) == pytest.approx(expected_attn_bytes)

    kda_cfg: dict[str, object] = {
        "architectures": ["CustomHybridCausalLM"],
        "model_type": "custom_hybrid_kda",
        "hidden_size": 512,
        "num_hidden_layers": _EIGHT_LAYER_COUNT,
        "num_attention_heads": _KDA_VALID_TP,
        "num_key_value_heads": _KDA_EXPECTED_GQA,
        "head_dim": 64,
        "full_attention_interval": 4,
        "linear_attn_config": {
            "num_heads": _KDA_VALID_TP,
            "head_dim": 64,
            "short_conv_kernel_size": 4,
        },
        "intermediate_size": 1024,
        "vocab_size": 32000,
    }
    kda_geom = _from_hf_config_dry_run(kda_cfg)
    kda_counts = count_layer_types(kda_geom)
    assert kda_counts.kda == _KDA_EXPECTED_LAYERS
    assert kda_counts.gqa == _KDA_EXPECTED_GQA
    assert is_valid_gdn_degree(kda_geom, _KDA_VALID_TP)
    assert not is_valid_gdn_degree(kda_geom, _KDA_BAD_DIV_TP)
    assert not is_valid_gdn_degree(kda_geom, _KDA_OVER_HEADS_TP)
    assert is_valid_gdn_degree(kda_geom, 1)
    assert is_valid_gdn_degree(kda_geom, _KDA_PAIR_TP)
    assert is_valid_gdn_degree(kda_geom, _KDA_SUB_TP)


@pytest.mark.parametrize(
    ("overrides", "expected_matrices"),
    [
        ({"ffn_num_matrices": NON_GATED_MATMUL_COUNT}, NON_GATED_MATMUL_COUNT),
        ({"ffn_num_matrices": GLU_MATMUL_COUNT}, GLU_MATMUL_COUNT),
        ({"is_gated_mlp": False}, NON_GATED_MATMUL_COUNT),
        ({"is_gated_mlp": True}, GLU_MATMUL_COUNT),
    ],
)
def test_ffn_matrix_count_overrides_and_moe_two_matrix(
    overrides: dict[str, object],
    expected_matrices: int,
) -> None:
    """Verify explicit ffn_num_matrices and is_gated_mlp overrides on locked config."""
    geometry = from_hf_config(
        override_locked_config("qwen3_5_397b_fp8.json", overrides)
    )
    assert geometry.ffn_num_matrices == expected_matrices


def test_moe_ffn_two_matrix_ratio_and_invalid_matrix_count() -> None:
    """Verify invalid ffn_num_matrices rejection and exact 2/3 MoE FFN weight ratio."""
    with pytest.raises(ValueError, match="Unsupported ffn_num_matrices"):
        from_hf_config(
            override_locked_config(
                "qwen3_5_397b_fp8.json", {"ffn_num_matrices": _INVALID_FFN_MATRICES}
            )
        )

    moe_gated = from_hf_config(load_locked_config("glm_5_2_fp8.json"))
    moe_non_gated = from_hf_config(
        override_locked_config(
            "glm_5_2_fp8.json", {"ffn_num_matrices": NON_GATED_MATMUL_COUNT}
        )
    )
    unit_no_router = Dtypes(router=0.0)
    gated_total, gated_dense = compute_w_ffn(moe_gated, unit_no_router, Parallel(tp=1))
    non_gated_total, non_gated_dense = compute_w_ffn(
        moe_non_gated, unit_no_router, Parallel(tp=1)
    )
    ratio = NON_GATED_MATMUL_COUNT / GLU_MATMUL_COUNT
    assert non_gated_dense / gated_dense == pytest.approx(ratio, rel=1e-9)
    assert (non_gated_total - non_gated_dense) / (
        gated_total - gated_dense
    ) == pytest.approx(ratio, rel=1e-9)


def test_dsa_layer_selection_masks_aliases_and_errors() -> None:
    """Verify bool masks, MLA/DSA/full-attention aliases, and invalid dsa_layers."""
    base_mla = _mla_dense_8layer_cfg()
    bool_mask = [True, False, True, False, False, False, False, False]
    mask_geom = from_hf_config({**base_mla, "dsa_layers": bool_mask})
    assert mask_geom.layer_types == (
        "dsa",
        "mla",
        "dsa",
        "mla",
        "mla",
        "mla",
        "mla",
        "mla",
    )
    mask_counts = count_layer_types(mask_geom)
    assert (mask_counts.mla, mask_counts.dsa) == (_EIGHT_LAYER_COUNT, _TWO_LAYER_COUNT)
    conflict_geom = from_hf_config(
        {
            **base_mla,
            "layer_types": ["dsa", "mla", "dsa", "mla", "mla", "mla", "mla", "mla"],
            "dsa_layers": [1, 3],
        }
    )
    assert conflict_geom.layer_types == (
        "mla",
        "dsa",
        "mla",
        "dsa",
        "mla",
        "mla",
        "mla",
        "mla",
    )

    alias_types = [
        "mla_attention",
        "dsa_attention",
        "sparse_mla",
        "attention",
        "mla",
        "dsa",
        "full_attention",
        "mla_attention",
    ]
    alias_geom = from_hf_config(
        {**base_mla, "layer_types": alias_types, "dsa_layers": [1, 2, 5]}
    )
    assert alias_geom.layer_types == (
        "mla",
        "dsa",
        "dsa",
        "mla",
        "mla",
        "dsa",
        "mla",
        "mla",
    )
    alias_counts = count_layer_types(alias_geom)
    assert (alias_counts.mla, alias_counts.dsa) == (
        _EIGHT_LAYER_COUNT,
        _THREE_LAYER_COUNT,
    )

    for bad_dsa_layers in (
        [True, False],
        [True, 1],
        ["0"],
        [-1],
        [_EIGHT_LAYER_COUNT],
    ):
        with pytest.raises(ValueError, match="dsa_layers"):
            from_hf_config({**base_mla, "dsa_layers": bad_dsa_layers})


def test_memory_tied_embeddings_replicated_on_pipeline_stages() -> None:
    """Verify tied embeddings charge an lm_head replica when PP > 1."""
    tied_cfg = override_locked_config(
        "qwen3_5_397b_fp8.json", {"tie_word_embeddings": True}
    )
    untied_cfg = override_locked_config(
        "qwen3_5_397b_fp8.json", {"tie_word_embeddings": False}
    )
    tied_geom = from_hf_config(tied_cfg)
    untied_geom = from_hf_config(untied_cfg)
    dtypes = load_locked_bundle("qwen3_5_397b_fp8.json").dtypes
    empty_kv = SeqKvLayout(0, 0)
    pp1_tied = hbm_breakdown_per_core_bytes(
        tied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=1), empty_kv
    )
    pp1_untied = hbm_breakdown_per_core_bytes(
        untied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=1), empty_kv
    )
    expected_lm_head_bytes = (
        float(tied_geom.vocab * tied_geom.hidden) * dtypes.lm_head / float(_TP_EIGHT)
    )
    assert (pp1_untied.weights - pp1_tied.weights) == pytest.approx(
        expected_lm_head_bytes, rel=1e-9
    )

    pp4_tied = hbm_breakdown_per_core_bytes(
        tied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=_PP_FOUR), empty_kv
    )
    pp4_untied = hbm_breakdown_per_core_bytes(
        untied_geom, dtypes, Parallel(tp=_TP_EIGHT, pp=_PP_FOUR), empty_kv
    )
    assert pp4_tied.weights == pytest.approx(pp4_untied.weights, rel=1e-9)


def _hand_bf16_mtp_weight_bytes(
    geom: ModelGeometry,
    router_bytes: float,
    tp_deg: int,
    ep_deg: int,
) -> float:
    """Compute per-core BF16 MTP layer weight bytes from geometry dimensions."""
    mtp_fc = 2.0 * float(geom.hidden * geom.hidden) * BF16_BYTES / float(tp_deg)
    if geom.kv_lora_rank > 0:
        nope_d = geom.qk_nope_head_dim
        rope_d = geom.qk_rope_head_dim
        v_hd = geom.v_head_dim or nope_d
        q_term = float(geom.hidden * geom.q_lora_rank) + float(
            geom.q_lora_rank * geom.num_heads * (nope_d + rope_d)
        ) / float(tp_deg)
        kv_term = float(geom.hidden * (geom.kv_lora_rank + rope_d)) + float(
            geom.kv_lora_rank * geom.num_heads * (nope_d + v_hd)
            + geom.num_heads * v_hd * geom.hidden
        ) / float(tp_deg)
        mtp_att = (q_term + kv_term) * BF16_BYTES
    else:
        q_mult = 2 if geom.attn_output_gate else 1
        gqa_hd = geom.global_head_dim if geom.global_head_dim > 0 else geom.head_dim
        kv_h = max(1, geom.num_kv_heads // tp_deg)
        q_o_elems = float(
            geom.hidden * geom.num_heads * gqa_hd * q_mult
            + geom.num_heads * gqa_hd * geom.hidden
        ) / float(tp_deg)
        kv_elems = float(2 * geom.hidden * kv_h * gqa_hd)
        mtp_att = (q_o_elems + kv_elems) * BF16_BYTES
    routed_ffn = (
        float(geom.num_experts // ep_deg)
        * float(geom.ffn_num_matrices * geom.hidden * geom.moe_inter)
        * BF16_BYTES
    )
    shared_ffn = (
        float(geom.ffn_num_matrices * geom.hidden * geom.shared_inter)
        * BF16_BYTES
        / float(tp_deg)
    )
    router_w = float(geom.hidden * geom.num_experts) * router_bytes
    return float(geom.mtp_layers) * (
        mtp_fc + mtp_att + routed_ffn + shared_ffn + router_w
    )


def _assert_fp4_isolation_and_layer_only_mtp(
    fixture_name: str,
    geom: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    expected_fc_ici_bytes: float,
) -> None:
    """Verify FP4-capable routing and layer-index-only MTP ignore pricing."""
    chip = CHIPS["tpu7x"]
    fp4_chip = dc_replace(chip, fp4_flops=chip.fp8_flops * 2.0)
    for mtp_width, mtp_label in (
        (BF16_BYTES, "bfloat16"),
        (FP8_BYTES, "fp8"),
        (FP8_BYTES, None),
    ):
        fp4_spec = spec_cycle_floor(
            geom,
            fp4_chip,
            parallel,
            SpecShape(batch=1, context=0, spec_k=1),
            FloorOptions(
                dtypes=dc_replace(dtypes, w_mtp=mtp_width, w_mtp_dtype=mtp_label)
            ),
        )
        fp4_draft_mods = {
            m.name: m for m in fp4_spec.modules if m.name.startswith("draft_")
        }
        for draft_mod in fp4_draft_mods.values():
            assert draft_mod.fp4_flops == 0.0
        if mtp_width >= BF16_BYTES:
            assert fp4_draft_mods["draft_fc"].bf16_flops > 0.0
            assert fp4_draft_mods["draft_moe"].bf16_flops > 0.0
        else:
            assert fp4_draft_mods["draft_fc"].fp8_flops > 0.0
            assert fp4_draft_mods["draft_moe"].fp8_flops > 0.0

    mtp_only_cfg = copy.deepcopy(load_locked_config(fixture_name))
    qcfg = mtp_only_cfg["quantization_config"]
    assert isinstance(qcfg, dict)
    qcfg["ignore"] = [f"model.layers.{geom.num_layers}*"]
    mtp_only_dtypes = dtypes_from_hf_config(mtp_only_cfg, chip=chip)
    assert mtp_only_dtypes.w_aux == pytest.approx(NVFP4_BYTES)
    assert mtp_only_dtypes.w_mtp == pytest.approx(BF16_BYTES)
    only_with_mtp = hbm_breakdown_per_core_bytes(
        geom, mtp_only_dtypes, parallel, SeqKvLayout(0, 0), chip=chip
    ).weights
    only_without_mtp = hbm_breakdown_per_core_bytes(
        dc_replace(geom, mtp_layers=0),
        mtp_only_dtypes,
        parallel,
        SeqKvLayout(0, 0),
        chip=chip,
    ).weights
    assert (only_with_mtp - only_without_mtp) == pytest.approx(
        _hand_bf16_mtp_weight_bytes(geom, mtp_only_dtypes.router, _TP_EIGHT, _TP_EIGHT),
        rel=1e-4,
    )
    only_spec = spec_cycle_floor(
        geom,
        fp4_chip,
        parallel,
        SpecShape(batch=1, context=0, spec_k=1),
        FloorOptions(dtypes=mtp_only_dtypes),
    )
    only_draft_fc = next(m for m in only_spec.modules if m.name == "draft_fc")
    expected_fc_bytes = 2.0 * float(geom.hidden * geom.hidden // _TP_EIGHT) * BF16_BYTES
    assert only_draft_fc.hbm_bytes == pytest.approx(expected_fc_bytes, rel=1e-9)
    assert only_draft_fc.ici_bytes == pytest.approx(expected_fc_ici_bytes, rel=1e-9)
    assert only_draft_fc.fp4_flops == 0.0
    assert only_draft_fc.bf16_flops > 0.0


def test_nvfp4_mtp_weights_priced_at_bf16() -> None:
    """Verify NVFP4 fixtures price ignored MTP layers at BF16 in HBM and spec."""
    for fp8_fixture in ("qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"):
        assert load_locked_bundle(fp8_fixture).dtypes.w_mtp is None

    parallel = Parallel(tp=_TP_EIGHT, ep=_TP_EIGHT, moe="ep")
    chip = CHIPS["tpu7x"]
    expected_gb = {
        "qwen3_5_397b_nvfp4.json": 1.655701504,
        "glm_5_2_nvfp4.json": 2.516844544,
    }
    expected_draft_fc_ici = {
        "qwen3_5_397b_nvfp4.json": 6144.0,
        "glm_5_2_nvfp4.json": 9216.0,
    }
    for fixture_name, expected_mtp_gb in expected_gb.items():
        bundle = load_locked_bundle(fixture_name)
        geom = bundle.geometry
        dtypes = bundle.dtypes
        assert dtypes.w_mtp == pytest.approx(BF16_BYTES)
        assert dtypes.w_mtp_dtype == "bfloat16"
        with_mtp = hbm_breakdown_per_core_bytes(
            geom, dtypes, parallel, SeqKvLayout(0, 0), chip=chip
        ).weights
        without_mtp = hbm_breakdown_per_core_bytes(
            dc_replace(geom, mtp_layers=0),
            dtypes,
            parallel,
            SeqKvLayout(0, 0),
            chip=chip,
        ).weights
        mtp_delta = with_mtp - without_mtp
        hand_mtp = _hand_bf16_mtp_weight_bytes(
            geom, dtypes.router, _TP_EIGHT, _TP_EIGHT
        )
        assert mtp_delta == pytest.approx(hand_mtp, rel=1e-4)
        assert mtp_delta / UNIT_GIGA == pytest.approx(expected_mtp_gb, rel=1e-4)

        spec_nvfp4 = spec_cycle_floor(
            geom,
            chip,
            parallel,
            SpecShape(batch=1, context=0, spec_k=1),
            FloorOptions(dtypes=dtypes),
        )
        spec_bf16_ref = spec_cycle_floor(
            geom,
            chip,
            parallel,
            SpecShape(batch=1, context=0, spec_k=1),
            FloorOptions(
                dtypes=dc_replace(
                    dtypes,
                    w_dense=BF16_BYTES,
                    w_expert=BF16_BYTES,
                    w_aux=BF16_BYTES,
                    w_dense_dtype="bfloat16",
                    w_expert_dtype="bfloat16",
                    act="a16",
                    w_mtp=None,
                    w_mtp_dtype=None,
                )
            ),
        )
        draft_mods = {
            m.name: m for m in spec_nvfp4.modules if m.name.startswith("draft_")
        }
        ref_draft_mods = {
            m.name: m for m in spec_bf16_ref.modules if m.name.startswith("draft_")
        }
        assert set(draft_mods) == set(ref_draft_mods)
        for mod_name, draft_mod in draft_mods.items():
            ref_mod = ref_draft_mods[mod_name]
            assert draft_mod.hbm_bytes == pytest.approx(ref_mod.hbm_bytes, rel=1e-9)
            assert draft_mod.bf16_flops == pytest.approx(ref_mod.bf16_flops, rel=1e-9)
            assert draft_mod.fp8_flops == 0.0
            assert draft_mod.fp4_flops == 0.0
        assert draft_mods["draft_fc"].ici_bytes == pytest.approx(
            expected_draft_fc_ici[fixture_name], rel=1e-9
        )
        assert draft_mods["draft_fc"].ici_bytes == pytest.approx(
            ref_draft_mods["draft_fc"].ici_bytes, rel=1e-9
        )
        _assert_fp4_isolation_and_layer_only_mtp(
            fixture_name, geom, dtypes, parallel, expected_draft_fc_ici[fixture_name]
        )


def test_is_mtp_ignored_entry_handles_whole_mlp_and_router_gates() -> None:
    """Verify MTP ignore matching distinguishes routed gate_proj from routers."""
    glm_layers = 78
    assert _is_mtp_ignored_entry("mtp.layers.0.mlp.experts.0.gate_proj", glm_layers)
    assert _is_mtp_ignored_entry("model.layers.78.mlp.experts.gate_up_proj", glm_layers)
    assert _is_mtp_ignored_entry("mtp.layers.0.mlp*", glm_layers)
    assert _is_mtp_ignored_entry("model.layers.78.mlp*", glm_layers)
    assert not _is_mtp_ignored_entry("mtp.layers.0.mlp.gate", glm_layers)
    assert not _is_mtp_ignored_entry(
        "model.layers.78.mlp.gate.e_score_correction_bias", glm_layers
    )
    assert not _is_mtp_ignored_entry("model.layers.78.mlp.shared_experts*", glm_layers)
    assert not _is_mtp_ignored_entry("model.layers.10.mlp*", glm_layers)

    cfg_base = {
        "torch_dtype": "bfloat16",
        "num_hidden_layers": glm_layers,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    for pat in (
        "mtp.layers.0.mlp.experts.0.gate_proj",
        "model.layers.78.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp*",
        "model.layers.78.mlp*",
    ):
        cfg = copy.deepcopy(cfg_base)
        cfg["quantization_config"]["ignore"] = [pat]
        dt = dtypes_from_hf_config(cfg)
        assert dt.w_mtp == pytest.approx(BF16_BYTES)
        assert dt.w_mtp_dtype == "bfloat16"

    cfg_non_mtp = copy.deepcopy(cfg_base)
    cfg_non_mtp["quantization_config"]["ignore"] = [
        "mtp.layers.0.mlp.gate",
        "model.layers.78.mlp.gate.e_score_correction_bias",
        "model.layers.78.mlp.shared_experts*",
        "model.layers.10.mlp*",
    ]
    dt_non_mtp = dtypes_from_hf_config(cfg_non_mtp)
    assert dt_non_mtp.w_mtp is None
    assert dt_non_mtp.w_mtp_dtype is None


def test_mtp_ignore_scope_isolates_experts_only_entries() -> None:
    """Verify experts-only MTP ignore keeps MTP dense/aux quantized and keeps act."""
    tpu_chip = CHIPS["tpu7x"]
    config = copy.deepcopy(load_locked_config("qwen3_5_397b_nvfp4.json"))
    qcfg = config["quantization_config"]
    assert isinstance(qcfg, dict)
    qcfg["ignore"] = ["mtp.layers.0.mlp.experts.*"]
    config["quantization_config"] = qcfg

    parsed_dtypes = dtypes_from_hf_config(config, chip=tpu_chip)
    resolved_mtp = resolve_mtp_dtypes(parsed_dtypes)
    assert resolved_mtp.w_expert == pytest.approx(BF16_BYTES)
    assert resolved_mtp.w_dense == pytest.approx(parsed_dtypes.w_dense)
    assert resolved_mtp.w_aux == pytest.approx(parsed_dtypes.w_aux)

    w4a8_dtypes = dc_replace(parsed_dtypes, act="a8")
    w4a8_mtp = resolve_mtp_dtypes(w4a8_dtypes)
    assert w4a8_mtp.act == "a8"


def test_mtp_attn_ignore_does_not_flip_main_dense_dtype() -> None:
    """Verify MTP self_attn ignore entries never dequantize main trunk w_dense."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    base_dt = dtypes_from_hf_config(base_cfg)

    mtp_cfg = copy.deepcopy(base_cfg)
    qcfg = mtp_cfg["quantization_config"]
    assert isinstance(qcfg, dict)
    ign_list = list(qcfg["modules_to_not_convert"])
    ign_list.extend(
        [
            "mtp.layers.0.self_attn.q_proj",
            "mtp.0.self_attn",
            "model.layers.60.self_attn.q_proj",
        ]
    )
    qcfg["modules_to_not_convert"] = ign_list
    mtp_dt = dtypes_from_hf_config(mtp_cfg)
    assert mtp_dt.w_dense == pytest.approx(base_dt.w_dense)
    assert mtp_dt.w_dense < BF16_BYTES

    trunk_cfg = copy.deepcopy(base_cfg)
    trunk_qcfg = trunk_cfg["quantization_config"]
    assert isinstance(trunk_qcfg, dict)
    trunk_ign = list(trunk_qcfg["modules_to_not_convert"])
    trunk_ign.append("model.layers.0.self_attn.q_proj")
    trunk_qcfg["modules_to_not_convert"] = trunk_ign
    trunk_dt = dtypes_from_hf_config(trunk_cfg)
    assert trunk_dt.w_dense == pytest.approx(BF16_BYTES)


def test_top_level_unlisted_model_type_fails_closed() -> None:
    """Verify unlisted top-level model_type fails closed even with valid text_config."""
    cfg = copy.deepcopy(load_locked_config("qwen3_5_397b_fp8.json"))
    cfg["model_type"] = "foo_bar"
    with pytest.raises(UnsupportedArchitectureError, match="foo_bar"):
        from_hf_config(cfg)
    with pytest.raises(UnsupportedArchitectureError, match="foo_bar"):
        resolve_model_identity(cfg)


_UNIT_BYTE_TOL = 1e-6


def _unit_hbm_weights(geom: ModelGeometry) -> float:
    """Return single-rank total weight bytes at 1.0 byte per parameter."""
    unit_dtypes = Dtypes(
        w_dense=1.0,
        w_expert=1.0,
        w_aux=1.0,
        kv=1.0,
        state=1.0,
        conv=1.0,
        router=1.0,
        lm_head=1.0,
    )
    return hbm_breakdown_per_core_bytes(
        geom,
        unit_dtypes,
        Parallel(tp=1, pp=1, ep=1),
        SeqKvLayout(seqs_per_dp=0, context=0),
    ).weights


def _assert_tier1(cfg: dict[str, object]) -> ConfigAudit:
    """Assert audit_hf_config blocks cfg at tier1 with empty geometry and return it."""
    audit = audit_hf_config(cfg)
    assert audit.onboarding_tier == "tier1_config_needed"
    assert audit.geometry is None
    assert audit.blocking_reasons
    return audit


def _null_text_top_qcfg(fixture: str, qcfg: dict[str, object]) -> dict[str, object]:
    """Clone a VLM fixture with null text quantization_config and a top override."""
    cfg = copy.deepcopy(load_locked_config(fixture))
    raw_text = cfg["text_config"]
    assert isinstance(raw_text, dict)
    cfg["text_config"] = {**raw_text, "quantization_config": None}
    cfg["quantization_config"] = qcfg
    return cfg


_UNLISTED_SYNTH_CFG: dict[str, object] = {
    "model_type": "unsupported_synthetic_arch",
    "architectures": ["UnsupportedSyntheticForCausalLM"],
    "hidden_size": 4096,
    "num_hidden_layers": 4,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 64000,
    "torch_dtype": "bfloat16",
}


def _nested_dict(root: dict[str, object], *keys: str) -> dict[str, object]:
    """Traverse and assert nested dict keys cleanly for static type narrowing."""
    cur: object = root
    for key in keys:
        assert isinstance(cur, dict)
        cur = cur[key]
    assert isinstance(cur, dict)
    return cur


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_audit_hf_config_locked_fixtures_tier0_and_param_parity(
    fixture_name: str,
) -> None:
    """Verify audit_hf_config reaches tier0_ready and param_counts matches unit HBM."""
    config = load_locked_config(fixture_name)
    audit = audit_hf_config(config)
    assert isinstance(audit, ConfigAudit)
    assert audit.onboarding_tier == "tier0_ready"
    assert audit.model_type_status == "listed"
    assert audit.unmapped_structural_keys == ()
    assert audit.blocking_reasons == ()
    assert audit.geometry == from_hf_config(config)
    assert audit.dtypes == dtypes_from_hf_config(config)
    assert audit.geometry is not None
    assert audit.layer_counts == count_layer_types(audit.geometry)
    assert isinstance(audit.param_counts, ParamBreakdown)
    assert audit.param_counts == param_counts(audit.geometry)
    unit_dtypes = Dtypes(
        w_dense=1.0,
        w_expert=1.0,
        w_aux=1.0,
        kv=1.0,
        state=1.0,
        conv=1.0,
        router=1.0,
        lm_head=1.0,
    )
    empty_kv = SeqKvLayout(seqs_per_dp=0, context=0)
    hbm_unit = hbm_breakdown_per_core_bytes(
        audit.geometry,
        unit_dtypes,
        Parallel(tp=1, pp=1, ep=1),
        empty_kv,
    )
    offloaded_host_tables = sum(
        float(spec.elem_count)
        * (
            1.0
            - host_table_hbm_fraction(
                spec,
                idx,
                empty_kv.host_table_residency,
                num_layers=audit.geometry.num_layers,
            )
        )
        for idx, spec in enumerate(audit.geometry.host_tables)
    )
    tot = audit.param_counts.total_params
    assert abs((tot - offloaded_host_tables) - hbm_unit.weights) <= _UNIT_BYTE_TOL
    assert 0.0 < audit.param_counts.active_params_per_token <= tot


def test_inspect_zero_drift_key_tracker_flags_unmapped_structural_key() -> None:
    """Verify KeyTracker catches unknown structural keys and isolates vision_config."""
    sample_hidden, sample_nested = 128, 2
    trk = KeyTracker({"hidden_size": sample_hidden, "nested": {"x": sample_nested}})
    assert trk["hidden_size"] == sample_hidden
    nested = trk["nested"]
    assert isinstance(nested, KeyTracker)
    assert nested["x"] == sample_nested
    assert trk.consumed_keys == frozenset({"hidden_size", "nested", "nested.x"})

    base_cfg = load_locked_config("glm_5_2_fp8.json")
    clean = audit_hf_config(base_cfg)
    assert clean.onboarding_tier == "tier0_ready"
    assert clean.unmapped_structural_keys == ()

    drifted = _assert_tier1(
        {
            **base_cfg,
            "custom_sparse_router_dim": 64,
            "ssm_cfg": {"d_state": 16},
            "state_size": 16,
        }
    )
    assert drifted.model_type_status == "listed"
    for key in ("custom_sparse_router_dim", "ssm_cfg", "state_size"):
        assert key in drifted.unmapped_structural_keys
    for excluded in ("hidden_size", "kv_lora_rank", "vocab_size"):
        assert excluded not in drifted.unmapped_structural_keys

    mm_audit = audit_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    assert mm_audit.onboarding_tier == "tier0_ready"
    assert "vision_config" in mm_audit.ignored_non_text_keys
    assert mm_audit.unmapped_structural_keys == ()


def test_param_counts_conservation_locked_and_overrides() -> None:
    """Verify closed-form parameter conservation on locked Qwen3.5 and overrides."""

    def _ov_params(fx: str, ov: dict[str, object]) -> ParamBreakdown:
        """Compute param_counts after applying JSON overrides to a locked fixture."""
        return param_counts(from_hf_config(override_locked_config(fx, ov)))

    hp = param_counts(from_hf_config(load_locked_config("qwen3_5_397b_fp8.json")))
    exp_attn = 15.0 * (4096 * (32 * 256 * 2 + 32 * 256 + 2 * 2 * 256))
    exp_qkv_r, exp_z_r = 2 * 16 * 128 + 64 * 128, 64 * 128
    exp_rec = 45.0 * (
        4096 * (exp_qkv_r + exp_z_r) + exp_z_r * 4096 + 4096 * 2 * 64 + exp_qkv_r * 4
    )
    exp_r, exp_s, exp_rt = (
        60.0 * 512 * 3 * 4096 * 1024,
        60.0 * 3 * 4096 * 1024,
        60.0 * 4096 * 512,
    )
    exp_emb = exp_head = float(248320 * 4096)
    exp_mtp = 2.0 * 4096 * 4096 + exp_attn / 15.0 + (exp_r + exp_s + exp_rt) / 60.0
    exp_tot = exp_attn + exp_rec + exp_r + exp_s + exp_rt + exp_emb + exp_head + exp_mtp
    exp_inact = (60.0 + 1.0) * (512 - 10) * 3.0 * 4096 * 1024
    for got, exp in (
        (hp.attention, exp_attn),
        (hp.linear_attention, exp_rec),
        (hp.moe_routed_ffn, exp_r),
        (hp.moe_shared_ffn, exp_s),
        (hp.router, exp_rt),
        (hp.embedding, exp_emb),
        (hp.lm_head, exp_head),
        (hp.mtp, exp_mtp),
        (hp.total_params, exp_tot),
        (hp.active_params_per_token, exp_tot - exp_inact),
    ):
        assert got == pytest.approx(exp)

    tied = _ov_params("qwen3_5_397b_fp8.json", {"tie_word_embeddings": True})
    assert tied.lm_head == 0.0
    assert (hp.total_params - tied.total_params) == pytest.approx(exp_head)

    two_m = _ov_params("glm_5_2_fp8.json", {"ffn_num_matrices": NON_GATED_MATMUL_COUNT})
    three_m = param_counts(from_hf_config(load_locked_config("glm_5_2_fp8.json")))
    ratio = NON_GATED_MATMUL_COUNT / GLU_MATMUL_COUNT
    assert (two_m.dense_ffn / three_m.dense_ffn) == pytest.approx(ratio)
    assert (two_m.moe_routed_ffn / three_m.moe_routed_ffn) == pytest.approx(ratio)


def test_audit_hf_config_blocked_tier_returns_none_payload_fields() -> None:
    """Verify blocked audit tiers emit None geometry/dtypes/counts/params."""
    audit = _assert_tier1(
        override_locked_config("qwen3_5_397b_fp8.json", {"unknown_structural_knob": 42})
    )
    assert "unknown_structural_knob" in audit.unmapped_structural_keys
    assert audit.dtypes is None
    assert audit.layer_counts is None
    assert audit.param_counts is None


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_cli_inspect_locked_fixtures_text_and_json(
    fixture_name: str,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI inspect emits tier0_ready text and JSON for locked fixtures."""
    cfg_path = locked_config_path(fixture_name)
    assert cli.main(["inspect", "--config", str(cfg_path)]) == 0
    text_out = capsys.readouterr().out
    for tok in (
        "onboarding_tier: tier0_ready",
        "model_type_status: listed",
        "param_counts:",
    ):
        assert tok in text_out

    assert cli.main(["inspect", "--config", str(cfg_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == INSPECT_SCHEMA
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["model_type_status"] == "listed"
    assert payload["param_counts"]["total_params"] > 0.0
    assert payload["dtypes"] is not None


def test_cli_inspect_fail_closed_tier2_blocker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI inspect fails closed with exit code 2 on unlisted architectures."""
    unlisted_path = tmp_path / "unsupported_synthetic_arch.json"
    unlisted_path.write_text(
        json.dumps({**_UNLISTED_SYNTH_CFG, "o_lora_rank": 16}), encoding="utf-8"
    )
    assert cli.main(["inspect", "--config", str(unlisted_path)]) == cli.EXIT_ERROR
    out_blocked = capsys.readouterr().out
    assert "onboarding_tier: tier2_primitive_needed" in out_blocked
    assert "model_type_status: unlisted_blocked" in out_blocked


@pytest.mark.parametrize(
    ("case_kind", "expected_fragment"),
    [
        ("vlm_collision", "hidden_size"),
        ("non_mapping_quant", "quantization_config"),
        ("unknown_quant_method", "quant_method"),
        ("unknown_quant_key", "unexpected_quant_knob"),
        ("unknown_mtp_key", "unknown_mtp_knob"),
        ("unknown_sparse_attn_key", "unknown_sa_knob"),
        ("null_text_quant_falls_back_to_top", "unsupported_top_level_v9"),
    ],
)
def test_audit_hf_config_blocks_vlm_collisions_and_unknown_nested_keys(
    case_kind: str, expected_fragment: str
) -> None:
    """Verify audit_hf_config catches VLM top-level collisions and nested keys."""
    if case_kind == "vlm_collision":
        cfg: dict[str, object] = {
            **load_locked_config("qwen3_5_397b_fp8.json"),
            "hidden_size": 1024,
        }
    elif case_kind == "null_text_quant_falls_back_to_top":
        cfg = _null_text_top_qcfg(
            "qwen3_5_397b_fp8.json",
            {"quant_method": "unsupported_top_level_v9", "bits": 8},
        )
    else:
        glm_base = load_locked_config("glm_5_2_fp8.json")
        raw_q = glm_base["quantization_config"]
        assert isinstance(raw_q, dict)
        mutators: dict[str, tuple[str, object]] = {
            "non_mapping_quant": ("quantization_config", ["bad_quant_list"]),
            "unknown_quant_method": (
                "quantization_config",
                {"quant_method": "unsupported_future_quant_v9", "bits": 8},
            ),
            "unknown_quant_key": (
                "quantization_config",
                {**raw_q, "unexpected_quant_knob": 99},
            ),
            "unknown_mtp_key": ("mtp", {"unknown_mtp_knob": 7}),
            "unknown_sparse_attn_key": ("sparse_attention", {"unknown_sa_knob": 3}),
        }
        key, val = mutators[case_kind]
        cfg = {**glm_base, key: val}

    audit = _assert_tier1(cfg)
    assert expected_fragment in " ".join(
        [*audit.unmapped_structural_keys, *audit.blocking_reasons]
    )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("hidden_size", None),
        ("vocab_size", 0),
        ("num_hidden_layers", True),
        ("sliding_window", "none"),
        ("layer_types", "full_attention"),
    ],
)
def test_inspect_cli_blocks_corrupted_structural_scalars_and_layer_types(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field_name: str,
    bad_value: object,
) -> None:
    """Verify inspect CLI fails closed when core structural fields are invalid."""
    cfg_path = tmp_path / f"bad_{field_name}.json"
    cfg_path.write_text(
        json.dumps({**load_locked_config("glm_5_2_fp8.json"), field_name: bad_value}),
        encoding="utf-8",
    )
    assert cli.main(["inspect", "--config", str(cfg_path), "--json"]) == cli.EXIT_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["onboarding_tier"] == "tier1_config_needed"
    assert payload["geometry"] is None
    assert payload["blocking_reasons"]


_SYNTH_DIMS = (1024, 4, 8, 2, 128, 2048, 16, 2, 512, 512, 32000)


def test_audit_catches_unmapped_config_groups_and_null_text_fallback() -> None:
    """Verify audit flags unknown config_groups keys and null text_config fallback."""
    nvfp4_cfg = copy.deepcopy(load_locked_config("glm_5_2_nvfp4.json"))
    g0 = _nested_dict(nvfp4_cfg, "quantization_config", "config_groups", "group_0")
    g0["mystery_group_knob"] = "surprise"
    _nested_dict(g0, "weights")["mystery_scheme_knob"] = 1
    group_audit = _assert_tier1(nvfp4_cfg)
    assert any("mystery_group_knob" in k for k in group_audit.unmapped_structural_keys)
    assert any("mystery_scheme_knob" in k for k in group_audit.unmapped_structural_keys)

    fb_audit = _assert_tier1(
        _null_text_top_qcfg(
            "qwen3_5_397b_fp8.json", {"quant_method": "fp8", "mystery_top_q_key": 1}
        )
    )
    assert "quantization_config.mystery_top_q_key" in fb_audit.unmapped_structural_keys


@pytest.mark.parametrize(
    "bad_quant_cfg",
    [
        {"quant_algo": "EXOTIC_UNKNOWN_ALGO"},
        {"algo": "EXOTIC_ALGO"},
        {"format": "unknown_quant_format"},
        {"scheme": "unknown_quant_scheme"},
        {"producer": {"name": "unknown_quantizer"}},
    ],
)
def test_quant_config_unknown_algo_and_scheme_fail_closed(
    bad_quant_cfg: dict[str, object],
) -> None:
    """Verify unknown quant_algo/format/scheme and empty indicators fail closed."""
    cfg = {
        **load_locked_config("glm_5_2_fp8.json"),
        "quantization_config": bad_quant_cfg,
    }
    _assert_tier1(cfg)
    with pytest.raises(ValueError, match="quant"):
        dtypes_from_hf_config(cfg, chip=CHIPS["tpu7x"])


@pytest.mark.parametrize(
    ("scope_key", "field_name", "bad_value"),
    [
        ("qcfg", "config_groups", [1, 2]),
        ("qcfg", "config_groups", {"g0": "not_a_dict"}),
        ("qcfg", "modules_to_not_convert", 123),
        ("qcfg", "ignore", {"a": 1}),
        ("qcfg", "weight_block_size", 128),
        ("qcfg", "weight_block_size", [0, 0]),
        ("qcfg", "bits", [8]),
        ("qcfg", "bits", "eight"),
        ("qcfg", "quantization", [1, 2]),
        ("scope", "mtp", 3),
        ("scope", "mtp", {"num_hidden_layers": "one"}),
        ("scope", "sparse_attention", [1, 2]),
        ("scope", "rope_scaling", 123),
        ("scope", "architectures", 42),
    ],
)
@pytest.mark.parametrize("fixture_name", ["glm_5_2_fp8.json", "qwen3_5_397b_fp8.json"])
def test_audit_rejects_malformed_structural_and_quant_field_types(
    fixture_name: str, scope_key: str, field_name: str, bad_value: object
) -> None:
    """Verify audit_hf_config blocks malformed JSON container and scalar types."""
    cfg = copy.deepcopy(load_locked_config(fixture_name))
    raw_text = cfg.get("text_config")
    scope = raw_text if isinstance(raw_text, dict) else cfg
    if scope_key == "qcfg":
        base_q = scope.get("quantization_config") or cfg.get("quantization_config")
        scope["quantization_config"] = (
            {"quant_method": "compressed-tensors", field_name: bad_value}
            if field_name == "config_groups"
            else {**(base_q if isinstance(base_q, dict) else {}), field_name: bad_value}
        )
    else:
        scope[field_name] = bad_value
    _assert_tier1(cfg)


def test_param_counts_excludes_inactive_mtp_experts_when_main_has_zero_moe() -> None:
    """Verify param_counts matches unit HBM and MTP active params without main MoE."""
    hid, nl, nh, kvh, hd, di, ne, tk, mi, si, voc = _SYNTH_DIMS
    geom = ModelGeometry(
        hidden=hid,
        num_layers=nl,
        layer_types=("full_attention",) * nl,
        num_heads=nh,
        num_kv_heads=kvh,
        head_dim=hd,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=ne,
        top_k=tk,
        moe_inter=mi,
        shared_inter=si,
        vocab=voc,
        mtp_layers=1,
        dense_inter=di,
        first_k_dense_replace=nl,
        ffn_kinds=("dense",) * nl,
    )
    bd = param_counts(geom)
    assert bd.total_params == pytest.approx(_unit_hbm_weights(geom))
    inactive_mtp = float((ne - tk) * GLU_MATMUL_COUNT * hid * mi)
    assert bd.active_params_per_token == pytest.approx(bd.total_params - inactive_mtp)


def test_audit_hf_config_checks_sparse_attention_config() -> None:
    """Verify audit_hf_config audits native MSA sparse_attention_config keys."""
    base_cfg = load_locked_config("minimax_m3_1_flash.json")
    clean_audit = audit_hf_config(base_cfg)
    assert clean_audit.onboarding_tier == "tier0_ready"
    assert clean_audit.model_type == "minimax_m3_vl"
    assert clean_audit.unmapped_structural_keys == ()
    assert clean_audit.geometry is not None
    assert clean_audit.geometry.model_id == "minimax_m3_vl"
    assert clean_audit.geometry.sparse_attn is not None
    assert clean_audit.geometry.sparse_attn.kind == "msa"

    cfg = copy.deepcopy(base_cfg)
    text_cfg = cfg["text_config"]
    assert isinstance(text_cfg, dict)
    sparse_cfg = text_cfg["sparse_attention_config"]
    assert isinstance(sparse_cfg, dict)
    sparse_cfg["novel_attention_factor"] = 42
    audit = audit_hf_config(cfg)
    assert audit.onboarding_tier == "tier1_config_needed"
    assert "sparse_attention_config.novel_attention_factor" in (
        audit.unmapped_structural_keys
    )

    top_cfg: dict[str, object] = copy.deepcopy(text_cfg)
    top_cfg["model_type"] = "minimax_m3_vl_text"
    top_cfg["architectures"] = ["MiniMaxM3SparseForCausalLM"]
    top_cfg["torch_dtype"] = cfg["torch_dtype"]
    top_cfg["quantization_config"] = copy.deepcopy(cfg["quantization_config"])
    top_sparse = top_cfg["sparse_attention_config"]
    assert isinstance(top_sparse, dict)
    del top_sparse["novel_attention_factor"]
    top_clean_audit = audit_hf_config(top_cfg)
    assert top_clean_audit.onboarding_tier == "tier0_ready"
    assert top_clean_audit.unmapped_structural_keys == ()

    top_sparse["novel_top_sparse_key"] = 7
    top_audit = audit_hf_config(top_cfg)
    assert top_audit.onboarding_tier == "tier1_config_needed"
    assert "sparse_attention_config.novel_top_sparse_key" in (
        top_audit.unmapped_structural_keys
    )


_MTP_DENSE_INTER_4096 = 4096
_PER_CHANNEL_GROUP_SIZE = -1
_EIGHT_BIT_QUANT = 8


def _assert_compound_quant_pricing(base_cfg: dict[str, object]) -> None:
    """Assert compound quant IDs and per-channel GPTQ resolve exact dtypes."""
    cases: tuple[tuple[dict[str, object], float, str, str, bool], ...] = (
        (
            {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4"},
            NVFP4_BYTES,
            "nvfp4",
            "a16",
            True,
        ),
        (
            {"quant_method": "modelopt", "quant_algo": "FP8_PER_CHANNEL"},
            FP8_BYTES,
            "fp8",
            "a8",
            False,
        ),
        ({"quant_algo": "float8"}, FP8_BYTES, "fp8", "a8", False),
        ({"quant_algo": "int8"}, FP8_BYTES, "int8", "a8", False),
        ({"quant_method": "w8a8"}, INT8_BYTES, "int8", "a8", False),
        ({"quant_method": "w8a16"}, INT8_BYTES, "int8", "a16", False),
        (
            {
                "quant_method": "gptq",
                "bits": _EIGHT_BIT_QUANT,
                "group_size": _PER_CHANNEL_GROUP_SIZE,
            },
            FP8_BYTES,
            "fp8",
            "a16",
            True,
        ),
    )
    for qcfg, exp_bytes, exp_label, exp_act, check_tier in cases:
        cfg = {**base_cfg, "quantization_config": qcfg}
        dt = dtypes_from_hf_config(cfg)
        assert dt.w_dense == pytest.approx(exp_bytes)
        assert dt.w_expert == pytest.approx(exp_bytes)
        assert dt.w_dense_dtype == exp_label
        assert dt.w_expert_dtype == exp_label
        assert dt.act == exp_act
        if check_tier:
            assert audit_hf_config(cfg).onboarding_tier == "tier0_ready"


def test_dtypes_from_hf_config_compound_and_unpriced_fail_closed() -> None:
    """Verify compound quant IDs price exact widths and unpriced schemes fail closed."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    _assert_compound_quant_pricing(base_cfg)

    vlm_audit = audit_hf_config(
        _null_text_top_qcfg("qwen3_5_397b_fp8.json", {"quant_method": "fp8"})
    )
    assert vlm_audit.onboarding_tier == "tier0_ready"
    assert vlm_audit.unmapped_structural_keys == ()

    for bad_qcfg in (
        {"quant_algo": "int4"},
        {"quant_method": "w4a16"},
        {"quant_method": "fp4"},
        {"quant_method": "modelopt"},
        {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
        {"quantization": {"producer": {"name": "unknown"}}},
    ):
        bad_cfg = {**base_cfg, "quantization_config": bad_qcfg}
        _assert_tier1(bad_cfg)
        with pytest.raises(ValueError, match="quantization_config"):
            dtypes_from_hf_config(bad_cfg)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("sliding_window", "none"),
        ("o_lora_rank", "bad"),
        ("index_topk", "bad"),
        ("kv_lora_rank", "bad"),
    ],
)
def test_audit_hf_config_malformed_scalar_returns_tier1(
    field_name: str, bad_value: object
) -> None:
    """Verify malformed structural scalars block at tier1 rather than crashing."""
    _assert_tier1({**load_locked_config("glm_5_2_fp8.json"), field_name: bad_value})


def test_param_counts_moe_with_dense_mtp_inter_exact_active() -> None:
    """Verify MoE model with dense mtp_inter > 0 keeps all MTP params active."""
    dm = dc_replace(
        from_hf_config(load_locked_config("qwen3_5_397b_fp8.json")),
        mtp_inter=_MTP_DENSE_INTER_4096,
    )
    assert dm.mtp_layers == 1
    assert dm.mtp_inter == _MTP_DENSE_INTER_4096
    bd = param_counts(dm)
    assert bd.total_params == pytest.approx(_unit_hbm_weights(dm))
    n_moe_ffn, _ = dm.ffn_layer_counts()
    assert n_moe_ffn > 0
    inact = float(
        n_moe_ffn
        * (dm.num_experts - dm.top_k)
        * dm.ffn_num_matrices
        * dm.hidden
        * dm.moe_inter
    )
    assert bd.active_params_per_token == pytest.approx(bd.total_params - inact)


def test_audit_hf_config_unlisted_model_dry_run_unmapped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify unlisted architecture runs _dry_run_blocked_audit and reports keys."""
    unlisted_cfg: dict[str, object] = {
        **_UNLISTED_SYNTH_CFG,
        "my_unknown_structural_key": 99,
    }
    audit = _assert_tier1(unlisted_cfg)
    assert audit.model_type_status == "unlisted_blocked"
    assert "my_unknown_structural_key" in audit.unmapped_structural_keys

    cfg_path = tmp_path / "unlisted_dry_run.json"
    cfg_path.write_text(json.dumps(unlisted_cfg), encoding="utf-8")
    assert cli.main(["inspect", "--config", str(cfg_path), "--json"]) == cli.EXIT_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["onboarding_tier"] == "tier1_config_needed"
    assert "my_unknown_structural_key" in payload["unmapped_structural_keys"]


_GENERATED_TABLES_START = "<!-- BEGIN GENERATED: roofline-doc-tables -->"
_GENERATED_TABLES_END = "<!-- END GENERATED -->"
_DOC_FLAG_PATTERN = re.compile(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9-]+")
_HELPER_SCRIPT_CHECK_PATTERN = re.compile(r"\S+\.py\s+--check\b")
_TEST_FILE_PATTERN = re.compile(r"\btest_[a-z0-9_]+\.py\b")


def _repo_root_with_docs_or_skip() -> Path:
    """Return repo root or skip when docs/ is excluded from packaged images."""
    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / "docs").is_dir():
        pytest.skip("docs/ directory is absent in packaged container builds.")
    return repo_root


def _read_onboarding_doc_or_skip() -> str:
    """Read roofline_onboarding.md or skip when docs/ is absent."""
    return (
        _repo_root_with_docs_or_skip()
        / "docs"
        / "user_guide"
        / "roofline_onboarding.md"
    ).read_text(encoding="utf-8")


def _collect_parser_long_flags(parser: argparse.ArgumentParser) -> set[str]:
    """Collect every registered --long-option across parser and all subparsers."""
    flags: set[str] = set()
    for action in getattr(parser, "_actions", ()):
        flags.update(opt for opt in action.option_strings if opt.startswith("--"))
        choices = getattr(action, "choices", None)
        if isinstance(choices, Mapping):
            for subparser in choices.values():
                if isinstance(subparser, argparse.ArgumentParser):
                    flags.update(_collect_parser_long_flags(subparser))
    return flags


def _find_subparser(
    parser: argparse.ArgumentParser, name: str
) -> argparse.ArgumentParser | None:
    """Return named subparser from an ArgumentParser, if registered."""
    for action in getattr(parser, "_actions", ()):
        choices = getattr(action, "choices", None)
        if isinstance(choices, Mapping) and name in choices:
            candidate = choices[name]
            if isinstance(candidate, argparse.ArgumentParser):
                return candidate
    return None


def test_onboarding_doc_provenance_flags_populate_supplied_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Layer-2 diffs, raw HF override round-trip, and supplied_values."""
    q35_path = Path(__file__).resolve().parent / "fixtures" / "qwen3_5_397b_fp8.json"
    base_argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(q35_path),
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--isl",
        "4096",
        "--osl",
        "512",
        "--prefix-hit-rate",
        "0.5",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "16",
    ]
    default_payload = run_cli_json(capsys, base_argv)
    assert isinstance(default_payload, dict)
    default_diffs = default_payload["provenance"]["hf_config_diffs"]
    assert default_diffs == default_payload["dtypes"]["hf_config_diffs"]
    assert {diff["field"]: diff["effective"] for diff in default_diffs} == {
        "kv_dtype": "fp8",
        "state_dtype": "bf16",
    }
    assert all(diff["source"] == "tpu_serving_bound" for diff in default_diffs)

    raw_hf_payload = run_cli_json(
        capsys, [*base_argv, "--kv-dtype", "bf16", "--state-dtype", "fp32"]
    )
    assert isinstance(raw_hf_payload, dict)
    assert raw_hf_payload["dtypes"]["kv_dtype"] == "bf16"
    assert raw_hf_payload["dtypes"]["kv_source"] == "flag"
    assert raw_hf_payload["dtypes"]["state_dtype"] == "float32"
    assert raw_hf_payload["dtypes"]["state_source"] == "flag"
    assert raw_hf_payload["provenance"]["hf_config_diffs"] == []
    assert raw_hf_payload["dtypes"]["hf_config_diffs"] == []

    payload = run_cli_json(
        capsys,
        [
            *base_argv,
            "--hbm-reserve-gb",
            "8",
            "--collective-latency-us",
            "5",
            "--moe-activation",
            "pigeonhole",
            "--kv-offload-gb",
            "64",
            "--dcn-gbit-per-s",
            "200",
            "--weight-dtype",
            "bf16",
            "--expert-weight-dtype",
            "nvfp4",
            "--aux-dtype",
            "fp8",
            "--kv-dtype",
            "bf16",
            "--state-dtype",
            "fp32",
        ],
    )
    assert isinstance(payload, dict)
    weight_diffs = {
        diff["field"]: (diff["effective"], diff["source"])
        for diff in payload["provenance"]["hf_config_diffs"]
    }
    assert weight_diffs == {
        "w_dense_dtype": ("bf16", "flag"),
        "w_expert_dtype": ("nvfp4", "flag"),
        "w_aux_dtype": ("fp8", "flag"),
    }

    fp8_override_payload = run_cli_json(
        capsys,
        [
            *base_argv,
            "--expert-weight-dtype",
            "fp8",
            "--kv-dtype",
            "bf16",
            "--state-dtype",
            "fp32",
        ],
    )
    assert isinstance(fp8_override_payload, dict)
    override_diffs = {
        diff["field"]: (diff["hf_config"], diff["effective"], diff["source"])
        for diff in fp8_override_payload["provenance"]["hf_config_diffs"]
    }
    assert override_diffs == {"w_expert_dtype": ("fp8_block", "fp8", "flag")}

    supplied_flags = {
        entry["flag"] for entry in payload["provenance"]["supplied_values"]
    }
    expected_flags = {
        "--hbm-reserve-gb",
        "--collective-latency-us",
        "--moe-activation",
        "--kv-offload-gb",
        "--dcn-gbit-per-s",
        "--weight-dtype",
        "--expert-weight-dtype",
        "--aux-dtype",
        "--kv-dtype",
        "--state-dtype",
    }
    assert expected_flags.issubset(supplied_flags)
    assert "--hbm-utilization" not in supplied_flags
    active_assumptions = {
        row["name"]: row["value"] for row in payload["solver_assumptions"]
    }
    assert "hbm_utilization" not in active_assumptions
    assert active_assumptions["hbm_reserve_gb"] == pytest.approx(8.0)
    assert active_assumptions["collective_latency_us"] == pytest.approx(5.0)
    assert active_assumptions["ep_uniform_routing"] == "pigeonhole"

    util_payload = run_cli_json(capsys, [*base_argv, "--hbm-utilization", "0.90"])
    assert isinstance(util_payload, dict)
    util_flags = {
        entry["flag"] for entry in util_payload["provenance"]["supplied_values"]
    }
    assert "--hbm-utilization" in util_flags
    util_assumptions = {
        row["name"]: row["value"] for row in util_payload["solver_assumptions"]
    }
    assert util_assumptions["hbm_utilization"] == pytest.approx(0.90)

    doc_text = _read_onboarding_doc_or_skip()
    for flag in (*expected_flags, "--hbm-utilization", "--aux-dtype"):
        assert flag in doc_text


def test_onboarding_doc_tables_match_generator() -> None:
    """Verify onboarding tables match render_docs_tables across all 7 models."""
    assert render_docs_tables.main(["--check"]) == 0
    doc_text = _read_onboarding_doc_or_skip()
    rendered = render_docs_tables.render_doc_tables()
    expected_block = rendered[rendered.index("## Supported Basis Models") :].strip()
    start_idx = doc_text.index(_GENERATED_TABLES_START) + len(_GENERATED_TABLES_START)
    end_idx = doc_text.index(_GENERATED_TABLES_END, start_idx)
    actual_block = doc_text[start_idx:end_idx].strip()
    assert actual_block == expected_block
    assert len(LOCKED_FIXTURE_FILES) == _EXPECTED_LOCKED_MODELS
    for fixture_name in LOCKED_FIXTURE_FILES:
        assert fixture_name in actual_block
        assert Path(fixture_name).stem in actual_block


def test_onboarding_doc_flags_exist_in_cli_parser() -> None:
    """Verify every CLI flag referenced in roofline_onboarding exists in cli parser."""
    doc_text = _read_onboarding_doc_or_skip()
    registered_flags = _collect_parser_long_flags(cli.build_parser())
    cleaned_doc = _HELPER_SCRIPT_CHECK_PATTERN.sub("", doc_text)
    documented_flags = set(_DOC_FLAG_PATTERN.findall(cleaned_doc))
    assert documented_flags
    unknown_flags = sorted(documented_flags - registered_flags)
    assert not unknown_flags, (
        f"Documented flags missing from CLI parser: {unknown_flags}"
    )
    required_guide_flags = {
        "--mode",
        "--pairs",
        "--max-instances",
        "--top-k",
        "--no-crossover",
        "--reference-layout",
        "--html",
        "--max-num-batched-tokens",
        "--prefill-draft",
        "--hbm-reserve-gb",
        "--hbm-utilization",
        "--aux-dtype",
        "--kv-dtype",
        "--draft-kv-dtype",
        "--state-dtype",
        "--execution",
        "--host-table-residency",
        "--draft-config",
    }
    assert required_guide_flags.issubset(documented_flags)


def test_onboarding_doc_solve_flags_match_solve_subparser() -> None:
    """Verify every flag documented in Section 1 exists on the solve subparser."""
    doc_text = _read_onboarding_doc_or_skip()
    sec1_start = doc_text.index("## 1. `solve` User Guide")
    sec1_end = doc_text.index("## 2. Layer-1 Hardware Facts", sec1_start)
    sec1_flags = set(
        _DOC_FLAG_PATTERN.findall(
            _HELPER_SCRIPT_CHECK_PATTERN.sub("", doc_text[sec1_start:sec1_end])
        )
    )
    assert sec1_flags

    solve_subparser = _find_subparser(cli.build_parser(), "solve")
    assert solve_subparser is not None
    solve_flags = _collect_parser_long_flags(solve_subparser)
    unknown_solve_flags = sorted(sec1_flags - solve_flags)
    assert not unknown_solve_flags, (
        f"Section 1 flags missing from solve subparser: {unknown_solve_flags}"
    )
    assert "--no-crossover" in sec1_flags


def test_onboarding_doc_symbols_and_nav_contracts() -> None:
    """Verify documented symbols, canonical IDs, test filenames, and docs nav."""
    documented_callables = (
        supports,
        from_hf_config,
        audit_hf_config,
        resolve_model_identity,
        load_hf_config_with_identity,
        scale_pp_stage_floor,
        dtypes_from_hf_config,
        from_jax,
        chip_catalog,
    )
    assert all(
        {"config", "model_or_path", "geometry", "name"}
        & set(inspect.signature(fn).parameters)
        or fn is chip_catalog
        for fn in documented_callables
    )
    documented_types = (
        ConfigAudit,
        ChipOverrides,
        ChipSpec,
        SliceTopology,
        ModelGeometry,
        Dtypes,
        HfConfigDiff,
        ModelSpec,
    )
    assert all(hasattr(cls, "__dataclass_fields__") for cls in documented_types)
    expected_canonical = {
        "qwen3_5_moe",
        "glm_moe_dsa",
        "deepseek_v41",
        "minimax_m3_vl",
        "qwen4_exp",
    }
    assert expected_canonical == set(SUPPORTED_MODELS)
    tpu7x = CHIPS["tpu7x"]
    assert tpu7x.supports_fp8_matmul is True
    assert tpu7x.supports_int8_matmul is False
    assert tpu7x.supports_int4_matmul is False
    assert "serving_bound" in inspect.signature(dtypes_from_hf_config).parameters
    assert tuple(inspect.signature(from_jax).parameters) == (
        "name",
        "version",
        "overrides",
    )
    assert set(VALID_CHIP_PROVENANCE) == {
        "public_spec",
        "jax_tpu_info",
        "measured_microbench",
        "projected",
    }
    doc_text = _read_onboarding_doc_or_skip()
    for symbol_name in (
        *expected_canonical,
        "supports",
        "from_hf_config",
        "audit_hf_config",
        "ConfigAudit",
        "resolve_model_identity",
        "load_hf_config_with_identity",
        "SUPPORTED_MODELS",
        "CHIPS",
        "scale_pp_stage_floor",
        "dtypes_from_hf_config",
        "serving_bound=False",
        "hf_config_diffs",
        "HfConfigDiff",
        "from_jax",
        "chip_catalog",
        "ChipOverrides",
        "ChipSpec",
        "supports_fp8_matmul",
        "supports_int8_matmul",
        "supports_int4_matmul",
        "SliceTopology",
        "ModelGeometry",
        "Dtypes",
        "ModelSpec",
        "VALID_CHIP_PROVENANCE",
        "PAIR_INSTANCES_CAPPED",
        "resident_batch_cap",
        "--draft-kv-dtype",
        "chip.hbm_bytes",
        "hf_loader.py",
        "step.py",
        "partition.py",
        "test_roofline_grid_invariants.py",
        "knee_batch",
        "# Dtypes:",
        "# Settings:",
        "# Recommended:",
    ):
        assert symbol_name in doc_text
    for stale_symbol in (
        "_DEFAULT_TPU_CAPS",
        "TPU_7X",
        "test_roofline_invariants.py",
        "chip.hbm_bytes / chip.cores_per_chip",
    ):
        assert stale_symbol not in doc_text

    tests_dir = Path(__file__).resolve().parent
    referenced_tests = set(_TEST_FILE_PATTERN.findall(doc_text))
    assert referenced_tests
    missing_tests = sorted(
        name for name in referenced_tests if not (tests_dir / name).is_file()
    )
    assert not missing_tests, f"Missing test files cited in doc: {missing_tests}"

    repo_root = _repo_root_with_docs_or_skip()
    readme_text = (repo_root / "docs" / "README.md").read_text(encoding="utf-8")
    assert "user_guide/roofline_onboarding.md" in readme_text
    mkdocs_path = repo_root / "mkdocs.yml"
    if mkdocs_path.is_file():
        assert "user_guide/roofline_onboarding.md" in mkdocs_path.read_text(
            encoding="utf-8"
        )
