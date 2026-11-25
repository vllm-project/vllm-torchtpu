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
"""Onboarding audit, key-tracker, param-count oracle, and layer-selection tests."""

from __future__ import annotations

import pytest

from tests.roofline.conftest import (
    load_locked_bundle,
    load_locked_config,
    override_locked_config,
)
from vllm_torchtpu.roofline import (
    Dtypes,
    Parallel,
    SeqKvLayout,
    count_layer_types,
    from_hf_config,
    pass_costs,
    pp_stage_layer_scale,
)
from vllm_torchtpu.roofline.constants import (
    GLU_MATMUL_COUNT,
    NON_GATED_MATMUL_COUNT,
)
from vllm_torchtpu.roofline.geometry import _from_hf_config_dry_run
from vllm_torchtpu.roofline.memory import (
    compute_w_attn,
    compute_w_ffn,
    compute_w_rec,
    hbm_breakdown_per_core_bytes,
)
from vllm_torchtpu.roofline.modules import StepShape, kv_bytes_per_token_per_layer
from vllm_torchtpu.roofline.solver import is_valid_gdn_degree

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
