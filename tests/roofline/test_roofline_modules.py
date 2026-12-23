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
"""Unit tests for per-pass module byte, FLOP, and collective accounting."""

from __future__ import annotations

import math
import re
from dataclasses import replace as dc_replace
from typing import Any

import pytest

from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    load_locked_config,
    modules_by_name,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    Dtypes,
    FloorOptions,
    LayoutAxes,
    ModelGeometry,
    Parallel,
    SeqKvLayout,
    SolveOptions,
    StepShape,
    TrafficScenario,
    count_layer_types,
    dtypes_from_hf_config,
    format_layout_label,
    from_hf_config,
    hbm_breakdown_per_core_bytes,
    kv_bytes_per_core_parts,
    pass_costs,
    solve_serving_plan,
    step_floor,
)
from vllm_torchtpu.roofline.collectives import CollectiveConfig, make
from vllm_torchtpu.roofline.constants import (
    ACTIVATION_BYTES_BF16,
    BF16_BYTES,
    DEFAULT_VECTOR_TO_BF16_RATIO,
    FP4_BYTES,
    FP8_BYTES,
    MATMUL_FLOP_PER_MAC,
    VECTOR_MAX_ELEMENTS_PER_WORD,
    VECTOR_SUB_BYTE_ELEMENTS_PER_WORD,
)
from vllm_torchtpu.roofline.geometry import _from_hf_config_dry_run
from vllm_torchtpu.roofline.modules import (
    ModuleCost,
    _compute_gdn_cost,
    _compute_hc_lowrank_cost,
    _compute_kda_cost,
    _compute_lm_head_cost,
    _compute_moe_mlp_costs,
    _compute_ple_cost,
    _embed_collectives,
    _embed_mod_cached,
    _gdn_cached,
    _kda_cached,
    _moe_mlp_cached,
    _repeat_colls,
    _StepContext,
    _tail_non_attn_cached,
    activation_wire_bytes,
    ep_busiest_experts,
    experts_touched,
    kv_bytes_per_token_per_layer,
)
from vllm_torchtpu.roofline.occupancy import ExpertActivationModel
from vllm_torchtpu.roofline.step import combine_modules

DOC_DTYPES = Dtypes(kv=2.0, w_aux=1.0)


def test_qwen35_batch1_bytes_match_worked_example() -> None:
    """Verify batch-1 HBM byte footprint matches worked example for Qwen3.5."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8),
            StepShape(batch=1, rows_per_seq=1, context=90036),
            DOC_DTYPES,
        )
    }
    assert mods["gqa"].hbm_bytes == pytest.approx(220200960 + 1382952960, abs=1.0)
    assert mods["gdn"].hbm_bytes == pytest.approx(663828480 + 48015360, abs=1.0)
    assert mods["moe"].hbm_bytes == pytest.approx(
        943718400 + 94371840 + 251658240, abs=1.0
    )
    assert mods["lm_head"].hbm_bytes == pytest.approx(254279680, abs=1.0)
    total = sum(m.hbm_bytes for m in mods.values())
    assert total == pytest.approx(3859025920, abs=1.0)


def test_fused_path_splits_kv_in_group() -> None:
    """Verify KV cache bytes reduction when KV split is enabled."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, kv_split=4),
            StepShape(batch=1, rows_per_seq=1, context=90036),
            DOC_DTYPES,
        )
    }
    assert mods["gqa"].hbm_bytes == pytest.approx(220200960 + 345738240, abs=1.0)
    total = sum(m.hbm_bytes for m in mods.values())
    assert total == pytest.approx(2821811200, abs=1.0)


def test_collective_payload_and_count() -> None:
    """Verify collective communication count and wire payload totals."""
    expected_batch1_collectives = 122
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods1 = pass_costs(
        geometry, Parallel(tp=8), StepShape(batch=1, rows_per_seq=1), Dtypes()
    )
    assert sum(m.n_collectives for m in mods1) == expected_batch1_collectives
    assert sum(m.ici_bytes for m in mods1) == pytest.approx(5904432.0)
    mods4 = pass_costs(
        geometry, Parallel(tp=8), StepShape(batch=1, rows_per_seq=4), Dtypes()
    )
    assert sum(m.ici_bytes for m in mods4) == pytest.approx(23617728.0)
    mods_tp1 = pass_costs(
        geometry, Parallel(tp=1), StepShape(batch=1, rows_per_seq=1), Dtypes()
    )
    assert sum(m.n_collectives for m in mods_tp1) == 0
    assert sum(m.ici_bytes for m in mods_tp1) == 0.0


def test_tp32_shared_expert_shard_width() -> None:
    """Verify shared expert sharding and state bytes under TP32."""
    synthetic_tp32_cfg = {
        "text_config": {
            "hidden_size": 8192,
            "num_hidden_layers": 92,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 23,
            "model_type": "qwen3_5_moe",
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 32,
            "linear_num_value_heads": 128,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 2048,
            "shared_expert_intermediate_size": 2048,
            "vocab_size": 248320,
        }
    }
    geometry = from_hf_config(synthetic_tp32_cfg)
    mods = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=32),
            StepShape(batch=1, rows_per_seq=1, context=1024),
            DOC_DTYPES,
        )
    }
    expected_gdn_w = 69 * (8192 * (768 + 512) + 8192 * 8 + 768 * 4 + 512 * 8192)
    expected_gdn_st = 2 * 69 * (4 * 128 * 128 * 4 + 768 * 3 * 2)
    assert mods["gdn"].hbm_bytes == pytest.approx(
        expected_gdn_w + expected_gdn_st, abs=1.0
    )
    # Batch-1 routing touches top_k=10 experts; moe_inter/tp = 64 unpadded.
    expected_moe_w = 92 * (10.0 * 3 * 8192 * 64 + 3 * 8192 * 64 + 8192 * 512 * 2)
    assert mods["moe"].hbm_bytes == pytest.approx(expected_moe_w, abs=1.0)
    dense_att_cfg = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 11008,
        "vocab_size": 32000,
    }
    d_geom = from_hf_config(dense_att_cfg)
    d_mods = {
        m.name: m
        for m in pass_costs(
            d_geom, Parallel(tp=8), StepShape(batch=1, rows_per_seq=1), Dtypes()
        )
    }
    assert "gdn" not in d_mods
    assert "mlp" in d_mods


def test_non_hybrid_models_omit_absent_blocks_and_interval_layer_types() -> None:
    """Verify layer type counts and absent block filtering for non-hybrid models."""
    interval_cfg = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 4096,
        "num_hidden_layers": 8,
        "full_attention_interval": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 11008,
        "vocab_size": 32000,
    }
    expected_full_blocks = 2
    expected_linear_blocks = 6
    geometry = from_hf_config(interval_cfg)
    assert geometry.layer_types.count("full_attention") == expected_full_blocks
    assert geometry.layer_types.count("linear_attention") == expected_linear_blocks
    pure_att_geom = from_hf_config(
        {k: v for k, v in interval_cfg.items() if k != "full_attention_interval"}
    )
    pure_att_mods = {
        m.name: m
        for m in pass_costs(pure_att_geom, Parallel(tp=8), StepShape(), Dtypes())
    }
    assert "gdn" not in pure_att_mods
    assert "gqa" in pure_att_mods
    pure_lin_geom = from_hf_config(
        {
            **{k: v for k, v in interval_cfg.items() if k != "full_attention_interval"},
            "layer_types": ["linear_attention"] * 8,
        }
    )
    pure_lin_mods = {
        m.name: m
        for m in pass_costs(pure_lin_geom, Parallel(tp=8), StepShape(), Dtypes())
    }
    assert "gqa" not in pure_lin_mods
    assert "gdn" in pure_lin_mods


def test_ep_busiest_rank_closed_form() -> None:
    """Verify closed-form expected busiest rank values under uniform EP routing."""
    experts_per_rank = 64.0
    expected = (
        (1, 2.979897),
        (4, 8.031072),
        (16, 22.468799),
        (64, 50.896276),
        (256, 63.999832),
    )
    prev = 0.0
    for rows, val in expected:
        got = ep_busiest_experts(512, 10, rows, 8)
        assert got == pytest.approx(val, abs=1e-06)
        assert got > prev
        assert got <= experts_per_rank
        prev = got
    assert ep_busiest_experts(512, 10, 4, 1) == pytest.approx(
        experts_touched(512, 10, 4), rel=1e-12
    )
    assert ep_busiest_experts(0, 10, 4, 8) == 0.0


def test_stock_plan_ep_fp8kv_batch1_bytes() -> None:
    """Verify batch-1 HBM bytes for standard EP plan with FP8 KV cache."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods = pass_costs(
        geometry,
        Parallel(tp=8, moe="ep"),
        StepShape(batch=1, rows_per_seq=1, context=90036),
        Dtypes(),
    )
    by_name = {m.name: m for m in mods}
    assert by_name["moe"].hbm_bytes == pytest.approx(2595776984.77, abs=1.0)
    assert sum(m.hbm_bytes for m in mods) == pytest.approx(5168280024.77, abs=1.0)
    assert by_name["gqa"].hbm_bytes_min is not None
    logical_hbm = sum(m.hbm_bytes for m in mods) - (
        by_name["gqa"].hbm_bytes - by_name["gqa"].hbm_bytes_min
    )
    assert logical_hbm == pytest.approx(4476803544.77, abs=1.0)


def test_sequence_parallel_replicates_shared_expert() -> None:
    """Verify sequence parallel replicates shared expert weights."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=1, context=90036)
    stock = {
        m.name: m
        for m in pass_costs(geometry, Parallel(tp=8, moe="ep"), shape, Dtypes())
    }
    sp = {
        m.name: m
        for m in pass_costs(
            geometry, Parallel(tp=8, moe="ep", residual="sp"), shape, Dtypes()
        )
    }
    assert sp["moe"].hbm_bytes - stock["moe"].hbm_bytes == pytest.approx(
        660602880.0, abs=1.0
    )


def test_library_defaults_batch1_bytes() -> None:
    """Verify total HBM bytes with library default parameters."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods = pass_costs(
        geometry,
        Parallel(tp=8, kv_split=4),
        StepShape(batch=1, rows_per_seq=1, context=90036),
        Dtypes(state=2.0),
    )
    assert sum(m.hbm_bytes for m in mods) == pytest.approx(2801443840.0, abs=1.0)
    assert sum(m.strict_hbm_bytes for m in mods) == pytest.approx(2628574720.0, abs=1.0)


def test_ar_algorithm_wire_and_hops() -> None:
    """Verify wire bytes and hop counts across all-reduce algorithms."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=4)
    cases = (
        ("one_shot", 122, 27554016.0, 122),
        ("two_shot", 122, 6910176.0, 242),
        ("ring", 122, 6910176.0, 1694),
    )
    for algo, count, wire, hops in cases:
        mods = pass_costs(geometry, Parallel(tp=8, ar_algo=algo), shape, Dtypes())
        colls = [c for m in mods for c in m.collectives]
        assert len(colls) == count
        assert sum(c.wire_bytes for c in colls) == pytest.approx(wire, abs=1.0)
        assert sum(c.hops for c in colls) == hops


def test_sequence_parallel_collective_count() -> None:
    """Verify total collective count and hops under sequence parallel."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    mods = pass_costs(
        geometry,
        Parallel(tp=8, moe="ep", residual="sp"),
        StepShape(batch=1, rows_per_seq=4),
        Dtypes(),
    )
    expected_sp_colls = 123
    colls = [c for m in mods for c in m.collectives]
    assert len(colls) == expected_sp_colls
    # Physics minimum: embed_rs + 60*(entry_ag@1B + out_rs@2B) + tail_ag + logits.
    assert sum(c.wire_bytes for c in colls) == pytest.approx(2623712.0, abs=1.0)
    assert sum(c.hops for c in colls) == expected_sp_colls


def test_a2a_push_wire_bytes() -> None:
    """Verify all-to-all push wire bytes across residual modes."""
    expected_rep_colls = 122
    expected_sp_colls = 123
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=4)
    replicated_costs = pass_costs(
        geometry, Parallel(tp=8, moe="ep", moe_dispatch="a2a_push"), shape, Dtypes()
    )
    replicated_collectives = [c for m in replicated_costs for c in m.collectives]
    assert len(replicated_collectives) == expected_rep_colls
    # Local routing skips cross-EP push; replicated shared expert keeps moe_ar.
    assert sum(c.wire_bytes for c in replicated_collectives) == pytest.approx(
        27554016.0, abs=1.0
    )
    sp = pass_costs(
        geometry,
        Parallel(tp=8, moe="ep", moe_dispatch="a2a_push", residual="sp"),
        shape,
        Dtypes(),
    )
    sp_c = [c for m in sp for c in m.collectives]
    assert len(sp_c) == expected_sp_colls
    assert sum(c.wire_bytes for c in sp_c) == pytest.approx(2623712.0, abs=1.0)


def test_kv_split_adds_merge_collectives() -> None:
    """Verify merge collective addition when KV split is active."""
    expected_kv_split_colls = 167
    expected_xchg_colls = 137
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=4)
    ag_rs = pass_costs(
        geometry, Parallel(tp=8, kv_split=4, kv_merge="ag_rs"), shape, Dtypes()
    )
    c1 = [c for m in ag_rs for c in m.collectives]
    assert len(c1) == expected_kv_split_colls
    assert sum(c.wire_bytes for c in c1) == pytest.approx(28294176.0, abs=1.0)
    xchg = pass_costs(
        geometry, Parallel(tp=8, kv_split=4, kv_merge="exchange"), shape, Dtypes()
    )
    c2 = [c for m in xchg for c in m.collectives]
    assert len(c2) == expected_xchg_colls
    assert sum(c.wire_bytes for c in c2) == pytest.approx(27925536.0, abs=1.0)


def test_a16_routes_fp8_weights_to_bf16_peak() -> None:
    """Verify A16 activation routing, vector peak ratio, and sub-channel scale FLOPs."""
    assert pytest.approx(1.0 / 128.0) == DEFAULT_VECTOR_TO_BF16_RATIO
    assert CHIPS["tpu7x"].vector_flops == pytest.approx(
        1155000000000000.0 * DEFAULT_VECTOR_TO_BF16_RATIO
    )
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    m_a8 = pass_costs(geometry, Parallel(tp=8), shape, Dtypes(act="a8"))
    m_a16 = pass_costs(geometry, Parallel(tp=8), shape, Dtypes(act="a16"))
    assert sum(m.fp8_flops for m in m_a8) > 0.0
    assert sum(m.fp8_flops for m in m_a16) == 0.0
    tot_a8 = sum(m.fp8_flops + m.bf16_flops for m in m_a8)
    tot_a16 = sum(m.fp8_flops + m.bf16_flops for m in m_a16)
    assert tot_a16 == pytest.approx(tot_a8, rel=1e-12)
    geom_sub = dc_replace(geometry, weight_block_size=(128, 128))
    m_sub = pass_costs(geom_sub, Parallel(tp=8), shape, Dtypes(act="a8"))
    assert sum(m.vector_flops for m in m_sub) > sum(m.vector_flops for m in m_a8)


def test_invalid_plans_raise() -> None:
    """Verify invalid parallelism configurations raise ValueError."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=1)
    for bad in (
        Parallel(tp=8, kv_split=3),
        Parallel(tp=8, moe="tp_slice", residual="sp"),
        Parallel(tp=8, moe="tp_slice", moe_dispatch="a2a_push"),
        Parallel(tp=1, moe="ep", residual="sp"),
    ):
        with pytest.raises(ValueError, match=re.compile("Parallel.*(must|requires)")):
            pass_costs(geometry, bad, shape, Dtypes())


def test_uneven_pp8_and_gdn_recurrence_flops() -> None:
    """Verify pipeline parallel scaling and GDN recurrence FLOP calculations."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    m_dcp1 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, kv_split=1, moe="ep"),
            StepShape(batch=1, rows_per_seq=1, context=8192),
            Dtypes(kv=1.0),
        )
    }
    m_dcp1_ctx0 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, kv_split=1, moe="ep"),
            StepShape(batch=1, rows_per_seq=1, context=0),
            Dtypes(kv=1.0),
        )
    }
    kv_only_b = m_dcp1["gqa"].hbm_bytes - m_dcp1_ctx0["gqa"].hbm_bytes
    assert kv_only_b == pytest.approx(15.0 * 8192.0 * 1024.0, abs=1.0)
    kv_only_min_b = m_dcp1["gqa"].strict_hbm_bytes - m_dcp1_ctx0["gqa"].strict_hbm_bytes
    assert kv_only_min_b == pytest.approx(15.0 * 8192.0 * 512.0, abs=1.0)
    assert m_dcp1_ctx0["gdn"].bf16_flops > 45.0 * 4.0 * 8.0 * 128.0 * 128.0
    m_pp8 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=1, pp=8, pcp=2),
            StepShape(
                batch=0, rows_per_seq=0, context=0, state_writes=0, prefill_tokens=8192
            ),
            Dtypes(kv=1.0),
        )
    }
    m_pp1 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=1, pp=1, pcp=2),
            StepShape(
                batch=0, rows_per_seq=0, context=0, state_writes=0, prefill_tokens=8192
            ),
            Dtypes(kv=1.0),
        )
    }
    assert m_pp8["moe"].fp8_flops / m_pp1["moe"].fp8_flops == pytest.approx(
        8.0 / 60.0, rel=1e-06
    )
    assert ep_busiest_experts(4, 2, 8, 8) == pytest.approx(1.0)
    m_ep2_tp8 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, ep=2, moe="ep"),
            StepShape(batch=1, rows_per_seq=1, context=0),
            Dtypes(kv=1.0),
        )
    }
    m_ep8_tp8 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, ep=8, moe="ep"),
            StepShape(batch=1, rows_per_seq=1, context=0),
            Dtypes(kv=1.0),
        )
    }
    assert m_ep2_tp8["moe"].hbm_bytes < m_ep8_tp8["moe"].hbm_bytes
    assert m_ep2_tp8["moe"].fp8_flops == pytest.approx(
        m_ep8_tp8["moe"].fp8_flops, rel=1e-09
    )


def test_latent_moe_and_compressed_tensors_w4() -> None:
    """Verify latent MoE dimensions and 4-bit compressed tensor calculations."""
    latent_w4_cfg = {
        "model_type": "synthetic_latent_mla_moe",
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 384,
        "num_selected_experts": 8,
        "latent_moe_dim": 3584,
        "n_shared_experts": 1,
        "shared_expert_intermediate_size": 2048,
        "vocab_size": 163840,
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "num_bits": 4,
                        "strategy": "group",
                        "group_size": 32,
                        "scale_bytes": 2,
                    }
                }
            },
            "ignore": ["lm_head", "self_attn"],
        },
    }
    expected_top_k = 8
    expected_moe_inter = 3584
    g = _from_hf_config_dry_run(latent_w4_cfg)
    assert g.top_k == expected_top_k
    assert g.moe_inter == expected_moe_inter
    dtypes = dtypes_from_hf_config(latent_w4_cfg)
    assert dtypes.w_expert == pytest.approx(0.5625, abs=1e-06)
    pre_shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=4096,
        state_writes=0,
        prefill_tokens=4096,
        prefix_hit_rate=0.5,
    )
    mla_p1 = {
        m.name: m
        for m in pass_costs(g, Parallel(tp=8, pcp=1), pre_shape, Dtypes(kv=1.0))
    }["mla"]
    mla_p2 = {
        m.name: m
        for m in pass_costs(g, Parallel(tp=8, pcp=2), pre_shape, Dtypes(kv=1.0))
    }["mla"]
    assert mla_p2.bf16_flops == pytest.approx(0.5 * mla_p1.bf16_flops, rel=1e-06)


def test_pcp_moe_global_rows_and_flops_conservation() -> None:
    """Verify global row scaling and FLOP conservation under PCP and EP."""
    moe_cfg = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 0,
        "vocab_size": 32000,
    }
    geometry = from_hf_config(moe_cfg)
    dtypes = Dtypes(w_expert=1.0, w_dense=2.0, router=1.0, act="a8")
    pre_shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        state_writes=0,
        prefill_tokens=16,
        prefix_hit_rate=0.0,
    )
    par_pcp2 = Parallel(tp=2, pcp=2, moe="ep", ep=4, dp=1)
    par_tp4 = Parallel(tp=4, pcp=1, moe="ep", ep=4, dp=1)
    moe_pcp2 = {m.name: m for m in pass_costs(geometry, par_pcp2, pre_shape, dtypes)}[
        "moe"
    ]
    moe_tp4 = {m.name: m for m in pass_costs(geometry, par_tp4, pre_shape, dtypes)}[
        "moe"
    ]
    assert moe_pcp2.hbm_bytes == pytest.approx(moe_tp4.hbm_bytes, rel=1e-06)
    router_elems = float(4 * 2048 * 64)
    routed_fp8_pcp2 = moe_pcp2.fp8_flops - 2.0 * 8.0 * router_elems
    routed_fp8_tp4 = moe_tp4.fp8_flops - 2.0 * 16.0 * router_elems
    assert routed_fp8_pcp2 == pytest.approx(routed_fp8_tp4, rel=1e-06)
    mix_shape = StepShape(
        batch=4,
        rows_per_seq=1,
        context=512,
        state_writes=1,
        prefill_tokens=16,
        prefix_hit_rate=0.0,
    )
    par_mix = Parallel(tp=2, pcp=2, dp=2, moe="ep", ep=8, moe_dispatch="ag_ep")
    moe_mix = {m.name: m for m in pass_costs(geometry, par_mix, mix_shape, dtypes)}[
        "moe"
    ]
    exp_ed = ep_busiest_experts(64, 8, (4 + 8 * 2) * 2, 8)
    exp_w_bytes = exp_ed * float(4 * 3 * 2048 * 1024) * 1.0 + router_elems * 1.0
    assert moe_mix.hbm_bytes == pytest.approx(exp_w_bytes, rel=1e-06)


def test_dense_four_bit_weights_charge_unpack() -> None:
    """Verify 4-bit dense weights charge vector unpack operations."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    assert geometry.weight_block_size == (1, 1)
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=1024)

    def get_gqa(w_dense: float) -> ModuleCost:
        """Return GQA module cost for dense weight byte size."""
        mods = {
            m.name: m
            for m in pass_costs(
                geometry,
                parallel,
                shape,
                Dtypes(w_dense=w_dense),
            )
        }
        return mods["gqa"]

    m_half = get_gqa(0.5)
    m_one = get_gqa(1.0)
    m_two = get_gqa(2.0)

    # With weight_block_size == (1, 1), subchannel scaling is 0 for all dtypes.
    # Weight elements is the byte delta between 1.0 and 0.5 byte/elem over 0.5.
    weight_elems = (m_one.hbm_bytes - m_half.hbm_bytes) / 0.5
    assert (m_half.vector_flops - m_one.vector_flops) == pytest.approx(
        2.0 * weight_elems
    )
    assert (m_half.strict_vector_flops - m_one.strict_vector_flops) == pytest.approx(
        2.0
        * weight_elems
        * VECTOR_MAX_ELEMENTS_PER_WORD
        / VECTOR_SUB_BYTE_ELEMENTS_PER_WORD
    )

    # For w_dense >= 1.0, sub-byte unpack term is 0.0 and no other vector term
    # depends on w_dense.
    assert (m_one.strict_vector_flops - m_two.strict_vector_flops) == pytest.approx(0.0)


def test_routed_four_bit_experts_use_sub_byte_packing_in_strict_count() -> None:
    """Verify 4-bit routed experts scale unpack by word packing ratio."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)

    def get_moe_cost(expert_weight_bytes: float) -> ModuleCost:
        """Return MoE module cost for expert weight byte size."""
        module_costs = {
            module.name: module
            for module in pass_costs(
                geometry,
                parallel,
                shape,
                Dtypes(w_expert=expert_weight_bytes),
            )
        }
        return module_costs["moe"]

    moe_half = get_moe_cost(0.5)
    moe_one = get_moe_cost(1.0)

    routed_elems_min = (moe_one.strict_hbm_bytes - moe_half.strict_hbm_bytes) / 0.5
    assert (
        moe_half.strict_vector_flops - moe_one.strict_vector_flops
    ) == pytest.approx(
        2.0
        * routed_elems_min
        * VECTOR_MAX_ELEMENTS_PER_WORD
        / VECTOR_SUB_BYTE_ELEMENTS_PER_WORD
    )


def test_latent_projection_weights_charge_sub_byte_unpack() -> None:
    """Verify latent projection weights charge sub-byte unpack flops."""
    latent_hidden = 512
    raw_text_config = load_locked_config("qwen3_5_397b_nvfp4.json")["text_config"]
    assert isinstance(raw_text_config, dict)
    config = {
        **load_locked_config("qwen3_5_397b_nvfp4.json"),
        "text_config": {
            **raw_text_config,
            "routed_expert_hidden_size": latent_hidden,
        },
    }
    geometry = from_hf_config(config)
    assert geometry.routed_expert_hidden == latent_hidden

    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)

    def get_moe_module(dense_weight_bytes: float) -> ModuleCost:
        """Return MoE module cost for dense weight byte size."""
        module_costs = {
            module.name: module
            for module in pass_costs(
                geometry,
                parallel,
                shape,
                Dtypes(w_dense=dense_weight_bytes, w_expert=1.0),
            )
        }
        return module_costs["moe"]

    moe_half = get_moe_module(0.5)
    moe_one = get_moe_module(1.0)

    dense_elems = (moe_one.hbm_bytes - moe_half.hbm_bytes) / 0.5
    assert (moe_half.vector_flops - moe_one.vector_flops) == pytest.approx(
        2.0 * dense_elems
    )


def _dsa_base_geom(
    layer_types: tuple[str, ...],
    *,
    num_layers: int | None = None,
) -> ModelGeometry:
    """Build a compact DeepSeek-style MLA/DSA test geometry."""
    return ModelGeometry(
        hidden=2048,
        num_layers=len(layer_types) if num_layers is None else num_layers,
        layer_types=layer_types,
        num_heads=32,
        num_kv_heads=0,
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
        first_k_dense_replace=len(layer_types) if num_layers is None else num_layers,
        vocab=32000,
        mtp_layers=0,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=8,
        index_head_dim=64,
        index_topk=512,
    )


def test_dsa_layers_not_double_counted_conservation() -> None:
    """Verify DSA layers split cleanly from plain MLA without double counting."""
    parallel = Parallel(tp=4)
    shape = StepShape(batch=2, rows_per_seq=1, context=1024)
    dtypes = Dtypes(w_dense=1.0, kv=1.0, act="a8")

    pure_mla = {
        m.name: m
        for m in pass_costs(_dsa_base_geom(("mla", "mla")), parallel, shape, dtypes)
    }
    pure_dsa = {
        m.name: m
        for m in pass_costs(_dsa_base_geom(("dsa", "dsa")), parallel, shape, dtypes)
    }
    mixed = {
        m.name: m
        for m in pass_costs(
            _dsa_base_geom(("mla", "mla", "dsa", "dsa")), parallel, shape, dtypes
        )
    }

    assert "mla" not in pure_dsa
    assert "dsa" in pure_dsa
    assert "mla" in mixed
    assert "dsa" in mixed
    assert mixed["mla"].hbm_bytes == pytest.approx(pure_mla["mla"].hbm_bytes)
    assert mixed["dsa"].hbm_bytes == pytest.approx(pure_dsa["dsa"].hbm_bytes)
    assert mixed["mla"].strict_fp8_flops == pytest.approx(
        pure_mla["mla"].strict_fp8_flops
    )
    assert mixed["dsa"].strict_fp8_flops == pytest.approx(
        pure_dsa["dsa"].strict_fp8_flops
    )

    # Full 61-layer DSA model decode floor matches exact 1x DSA weight + KV footprint.
    full_layers = 61
    geom_v32 = dc_replace(
        _dsa_base_geom(("dsa",) * full_layers),
        hidden=7168,
        num_heads=128,
        dense_inter=2048,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
    )
    sf_v32 = step_floor(
        geom_v32, CHIPS["tpu7x"], Parallel(tp=8), StepShape(batch=1, context=4096)
    )
    v32_mods = {m.name: m for m in sf_v32.modules}
    assert "mla" not in v32_mods
    nq_tp = 128 // 8
    idx_heads_strict = max(1, 64 // 8)
    one_dsa_w = (
        7168 * 1536
        + 1536 * nq_tp * (128 + 64)
        + 7168 * (512 + 64)
        + 512 * nq_tp * (128 + 128)
        + (nq_tp * 128) * 7168
        + 1536 * idx_heads_strict * 128
        + 7168 * 128
        + 7168 * idx_heads_strict
    )
    exp_strict_dsa_hbm = float(full_layers) * (
        one_dsa_w * Dtypes().w_dense
        + 2048 * (512 + 64) * Dtypes().kv
        + 4096 * 128 * Dtypes().kv
    )
    assert v32_mods["dsa"].strict_hbm_bytes == pytest.approx(
        exp_strict_dsa_hbm, rel=1e-9
    )


def test_mla_prefill_strict_uses_non_absorbed_min_and_dsa_topk_cap() -> None:
    """Verify strict MLA prefill picks non-absorbed min cleanly and caps DSA pairs."""
    tp = 4
    geom_mla = _dsa_base_geom(("mla", "mla"))
    parallel = Parallel(tp=tp)
    dtypes = Dtypes(w_dense=1.0, kv=1.0, act="a8")
    num_q_heads = geom_mla.num_heads // tp
    n_layers = float(geom_mla.num_layers)
    q_w = (
        geom_mla.hidden * geom_mla.q_lora_rank
        + geom_mla.q_lora_rank
        * num_q_heads
        * (geom_mla.qk_nope_head_dim + geom_mla.qk_rope_head_dim)
    )
    kv_a = geom_mla.hidden * (geom_mla.kv_lora_rank + geom_mla.qk_rope_head_dim)
    ukv_layer = float(
        geom_mla.kv_lora_rank
        * num_q_heads
        * (geom_mla.qk_nope_head_dim + geom_mla.v_head_dim)
    )
    o_w = float((num_q_heads * geom_mla.v_head_dim) * geom_mla.hidden)
    base_elems = n_layers * float(q_w + kv_a) + n_layers * o_w
    ukv_elems = n_layers * ukv_layer

    # Uncached prefill: non-absorbed wins and ukv is not double-counted.
    uncached = StepShape(
        batch=0, rows_per_seq=0, context=512, prefill_tokens=512, prefix_hit_rate=0.0
    )
    mla_uncached = {
        m.name: m for m in pass_costs(geom_mla, parallel, uncached, dtypes)
    }["mla"]
    pairs_512 = 0.5 * 512.0 * 512.0
    score_w_mha = float(
        num_q_heads
        * (geom_mla.qk_nope_head_dim + geom_mla.qk_rope_head_dim + geom_mla.v_head_dim)
    )
    score_w_abs = float(
        num_q_heads * (2 * geom_mla.kv_lora_rank + geom_mla.qk_rope_head_dim)
    )
    exp_mha_fp8 = MATMUL_FLOP_PER_MAC * 512.0 * (base_elems + ukv_elems) + (
        pairs_512 * 2.0 * score_w_mha * n_layers
    )
    exp_abs_fp8 = MATMUL_FLOP_PER_MAC * 512.0 * (base_elems + ukv_elems) + (
        pairs_512 * 2.0 * score_w_abs * n_layers
    )
    assert mla_uncached.strict_fp8_flops == pytest.approx(exp_mha_fp8, rel=1e-9)
    assert mla_uncached.strict_fp8_flops < exp_abs_fp8
    assert mla_uncached.strict_bf16_flops == 0.0

    # Large cached prefix + tiny prefill: absorbed wins over recomputing cached ukv.
    hit_heavy = StepShape(
        batch=0,
        rows_per_seq=0,
        context=8192,
        prefill_tokens=8192,
        prefix_hit_rate=0.999,
    )
    mla_hit = {m.name: m for m in pass_costs(geom_mla, parallel, hit_heavy, dtypes)}[
        "mla"
    ]
    cached_pref = round(8192 * 0.999)
    eff_pref = math.ceil(8192 * (1.0 - 0.999))
    hit_pairs = float(eff_pref) * (float(cached_pref) + 0.5 * float(eff_pref))
    exp_hit_abs = MATMUL_FLOP_PER_MAC * float(eff_pref) * (base_elems + ukv_elems) + (
        hit_pairs * 2.0 * score_w_abs * n_layers
    )
    exp_hit_mha = MATMUL_FLOP_PER_MAC * (
        float(eff_pref) * base_elems + float(cached_pref + eff_pref) * ukv_elems
    ) + (hit_pairs * 2.0 * score_w_mha * n_layers)
    assert mla_hit.strict_fp8_flops == pytest.approx(exp_hit_abs, rel=1e-9)
    assert mla_hit.strict_fp8_flops < exp_hit_mha

    # DSA ramp + topk cap with PCP=2: sum_{pos=257..1024} min(pos, 512) / 2.
    geom_dsa = _dsa_base_geom(("dsa", "dsa"))
    idx_heads_strict = max(1, geom_dsa.index_n_heads // tp)
    idx_w = float(
        geom_dsa.q_lora_rank * idx_heads_strict * geom_dsa.index_head_dim
        + geom_dsa.hidden * geom_dsa.index_head_dim
        + geom_dsa.hidden * idx_heads_strict
    )
    dsa_base = base_elems + n_layers * idx_w
    dsa_shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=2048,
        prefill_tokens=1024,
        prefix_hit_rate=0.25,
    )
    dsa_mod = {
        m.name: m
        for m in pass_costs(geom_dsa, Parallel(tp=tp, pcp=2), dsa_shape, dtypes)
    }["dsa"]
    c_prefix = round(1024 * 0.25)
    p_rank = math.ceil(1024 * 0.75 / 2)
    topk = geom_dsa.index_topk
    ramp_len = topk - c_prefix
    cap_len = (c_prefix + p_rank * 2) - topk
    dsa_pairs_per_rank = (
        float(ramp_len) * (float(c_prefix) + 0.5 * float(ramp_len))
        + float(cap_len * topk)
    ) / 2.0
    key_tokens_per_rank = float(c_prefix) / 2.0 + float(p_rank)
    idx_score_strict = (
        (float(p_rank * 2) * (float(c_prefix) + float(p_rank)))
        / 2.0
        * MATMUL_FLOP_PER_MAC
        * float(max(1, geom_dsa.index_n_heads // tp) * geom_dsa.index_head_dim)
        * n_layers
    )
    exp_dsa_strict = (
        MATMUL_FLOP_PER_MAC * float(p_rank) * dsa_base
        + MATMUL_FLOP_PER_MAC * key_tokens_per_rank * ukv_elems
        + dsa_pairs_per_rank * 2.0 * score_w_mha * n_layers
        + idx_score_strict
    )
    assert dsa_mod.strict_fp8_flops == pytest.approx(exp_dsa_strict, rel=1e-9)


def test_pcp_kv_ag_uses_kv_and_latent_dims() -> None:
    """Verify pcp_kv_ag transfers KV or latent bytes instead of query heads."""
    tp = 2
    pcp = 4
    parallel = Parallel(tp=tp, pcp=pcp)
    shape = StepShape(
        batch=0, rows_per_seq=0, context=1024, prefill_tokens=128, prefix_hit_rate=0.0
    )
    global_pre_toks = 128.0
    num_heads = 32
    num_kv_heads = 4
    kvh_tp = num_kv_heads // tp

    def _pcp_kv_ag_payload(
        layer_type: str,
        dtypes: Dtypes,
        *,
        dims: tuple[int, int, int, int, int] = (128, 0, 0, 0, 0),
    ) -> float:
        """Extract single-layer pcp_kv_ag collective payload bytes."""
        head_dim, global_head_dim, sliding_window, kv_lora_rank, rope_dim = dims
        geometry = ModelGeometry(
            hidden=2048,
            num_layers=1,
            layer_types=(layer_type,),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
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
            first_k_dense_replace=1,
            vocab=32000,
            mtp_layers=0,
            global_head_dim=global_head_dim,
            sliding_window=sliding_window,
            q_lora_rank=1024 if layer_type in ("mla", "dsa") else 0,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=128 if layer_type in ("mla", "dsa") else 0,
            qk_rope_head_dim=rope_dim,
            v_head_dim=128 if layer_type in ("mla", "dsa") else 0,
            index_n_heads=8 if layer_type == "dsa" else 0,
            index_head_dim=64 if layer_type == "dsa" else 0,
            index_topk=256 if layer_type == "dsa" else 0,
        )
        mods = {m.name: m for m in pass_costs(geometry, parallel, shape, dtypes)}
        mod_key = (
            "gqa"
            if layer_type == "full_attention"
            else ("swa" if layer_type == "sliding_attention" else layer_type)
        )
        pcp_colls = [c for c in mods[mod_key].collectives if c.name == "pcp_kv_ag"]
        assert len(pcp_colls) == 1
        return pcp_colls[0].payload

    assert _pcp_kv_ag_payload(
        "full_attention", Dtypes(kv=1.0), dims=(128, 256, 0, 0, 0)
    ) == pytest.approx(global_pre_toks * float(2 * kvh_tp * 256) * 1.0)
    assert _pcp_kv_ag_payload(
        "full_attention", Dtypes(kv=2.0), dims=(128, 256, 0, 0, 0)
    ) == pytest.approx(global_pre_toks * float(2 * kvh_tp * 256) * 2.0)
    assert _pcp_kv_ag_payload(
        "sliding_attention", Dtypes(kv=1.0), dims=(128, 0, 128, 0, 0)
    ) == pytest.approx(global_pre_toks * float(2 * kvh_tp * 128) * 1.0)
    assert _pcp_kv_ag_payload(
        "mla", Dtypes(kv=1.0), dims=(128, 0, 0, 512, 64)
    ) == pytest.approx(global_pre_toks * float(512 + 64) * 1.0)
    assert _pcp_kv_ag_payload(
        "dsa", Dtypes(kv=2.0), dims=(128, 0, 0, 512, 64)
    ) == pytest.approx(global_pre_toks * float(512 + 64 + 64) * 2.0)


def test_moe_strict_bound_never_exceeds_serial_or_valid_schedule() -> None:
    """Verify EP busiest floor and strict LHS padding stay valid lower bounds."""
    moe_geom = ModelGeometry(
        hidden=2048,
        num_layers=2,
        layer_types=("full_attention", "full_attention"),
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=16,
        top_k=1,
        moe_inter=512,
        shared_inter=0,
        dense_inter=0,
        first_k_dense_replace=0,
        vocab=32000,
        mtp_layers=0,
    )
    sf_k1 = step_floor(
        moe_geom,
        CHIPS["tpu7x"],
        Parallel(tp=1, ep=8, moe="ep", dp=1),
        StepShape(batch=1, rows_per_seq=1, context=512),
    )
    assert sf_k1.hbm_bound_s <= sf_k1.hbm_s
    assert sf_k1.hard_floor_s <= sf_k1.serial_estimate_s

    # ep_busiest_experts checks single-token upper cap and remainder pigeonhole min.
    non_div_e = 10
    non_div_ranks = 4
    busiest_k1 = ep_busiest_experts(non_div_e, 1, 1, non_div_ranks)
    assert busiest_k1 == pytest.approx(1.0, rel=1e-12)
    non_div_k_all = 10
    busiest_all = ep_busiest_experts(non_div_e, non_div_k_all, 1, non_div_ranks)
    pigeonhole_all = float(math.ceil(min(non_div_e, non_div_k_all) / non_div_ranks))
    assert busiest_all >= pigeonhole_all
    assert busiest_all == pytest.approx(pigeonhole_all, rel=1e-12)

    # M=33, K=8, E=16, L=32 allows a valid 9-tile (288-row) schedule.
    lhs_floor = 32
    m_rows = 33
    top_k = 8
    geom_m33 = dc_replace(moe_geom, top_k=top_k, moe_inter=512)
    dtypes = Dtypes(w_dense=1.0, w_expert=1.0, router=1.0, act="a8")
    moe_m33 = {
        m.name: m
        for m in pass_costs(
            geom_m33,
            Parallel(tp=1),
            StepShape(batch=m_rows, rows_per_seq=1, context=0),
            dtypes,
            mxu_lhs_rows_fp8=lhs_floor,
        )
    }["moe"]
    router_fp8 = (
        MATMUL_FLOP_PER_MAC
        * float(m_rows * geom_m33.num_layers)
        * float(geom_m33.hidden * geom_m33.num_experts)
    )
    routed_strict_fp8 = moe_m33.strict_fp8_flops - router_fp8
    per_row_routed_fp8 = MATMUL_FLOP_PER_MAC * float(
        geom_m33.num_layers * 3 * geom_m33.hidden * geom_m33.moe_inter
    )
    valid_9_tile_schedule_fp8 = 9.0 * float(lhs_floor) * per_row_routed_fp8
    assert routed_strict_fp8 == pytest.approx(
        float(m_rows * top_k) * per_row_routed_fp8, rel=1e-9
    )
    assert routed_strict_fp8 <= valid_9_tile_schedule_fp8


def test_latent_moe_dense_projections_unpadded() -> None:
    """Verify latent MoE dense up/down projections stay outside grouped padding."""
    latent_hidden = 256
    tp = 8
    batch_rows = 4
    lhs_floor = 32
    raw_text = load_locked_config("qwen3_5_397b_nvfp4.json")["text_config"]
    assert isinstance(raw_text, dict)
    geometry = dc_replace(
        from_hf_config(
            {
                **load_locked_config("qwen3_5_397b_nvfp4.json"),
                "text_config": {**raw_text},
            }
        ),
        routed_expert_hidden=latent_hidden,
        shared_inter=1024,
    )
    n_moe = len(
        [
            idx
            for idx in range(geometry.num_layers)
            if idx >= geometry.first_k_dense_replace and geometry.num_experts > 0
        ]
    )
    parallel = Parallel(tp=tp, moe="tp_slice")
    shape = StepShape(batch=batch_rows, rows_per_seq=1, context=0)
    dtypes = Dtypes(w_dense=1.0, w_expert=1.0, router=1.0, act="a8")

    moe_pad = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dtypes,
            mxu_m_tile=128,
            mxu_lhs_rows_fp8=lhs_floor,
        )
    }["moe"]
    moe_unpad = {
        m.name: m
        for m in pass_costs(
            geometry, parallel, shape, dtypes, mxu_m_tile=1, mxu_lhs_rows_fp8=1
        )
    }["moe"]

    routed_base_fp8 = (
        MATMUL_FLOP_PER_MAC
        * float(batch_rows * n_moe)
        * float(geometry.top_k * 3 * latent_hidden)
        * (float(geometry.moe_inter) / float(tp))
    )
    latent_fp8 = (
        MATMUL_FLOP_PER_MAC
        * float(batch_rows * n_moe)
        * float(2 * geometry.hidden * latent_hidden / tp)
    )
    shared_fp8 = (
        MATMUL_FLOP_PER_MAC
        * float(batch_rows * n_moe)
        * float(3 * geometry.hidden * (geometry.shared_inter // tp))
    )
    router_fp8 = (
        MATMUL_FLOP_PER_MAC
        * float(batch_rows * n_moe)
        * float(geometry.hidden * geometry.num_experts)
    )
    strict_mult = float(lhs_floor) / float(batch_rows)
    assert moe_unpad.strict_fp8_flops == pytest.approx(
        routed_base_fp8 + latent_fp8 + shared_fp8 + router_fp8, rel=1e-9
    )
    assert moe_pad.strict_fp8_flops == pytest.approx(
        routed_base_fp8 * strict_mult + latent_fp8 + shared_fp8 + router_fp8, rel=1e-9
    )
    assert (moe_pad.strict_fp8_flops - moe_unpad.strict_fp8_flops) == pytest.approx(
        routed_base_fp8 * (strict_mult - 1.0), rel=1e-9
    )

    ed_nom = experts_touched(geometry.num_experts, geometry.top_k, batch_rows)
    m_per_touched = float(batch_rows * geometry.top_k) / ed_nom
    nom_mult = float(math.ceil(m_per_touched / 128.0) * 128.0) / m_per_touched
    assert moe_pad.fp8_flops == pytest.approx(
        routed_base_fp8 * nom_mult + latent_fp8 + shared_fp8 + router_fp8, rel=1e-9
    )


def test_moe_lhs_floor_follows_precision_bucket() -> None:
    """Verify strict MoE LHS row floor tracks active matmul precision bucket."""
    tp = 8
    raw_text = load_locked_config("qwen3_5_397b_nvfp4.json")["text_config"]
    assert isinstance(raw_text, dict)
    geometry = dc_replace(
        from_hf_config(
            {
                **load_locked_config("qwen3_5_397b_nvfp4.json"),
                "text_config": {**raw_text},
            }
        ),
        shared_inter=0,
    )
    n_moe = geometry.num_layers
    parallel = Parallel(tp=tp, moe="tp_slice")
    shape = StepShape(batch=1, rows_per_seq=1, context=0)

    routed_base = (
        MATMUL_FLOP_PER_MAC
        * float(n_moe * geometry.top_k * 3 * geometry.hidden)
        * (float(geometry.moe_inter) / float(tp))
    )
    router_base = MATMUL_FLOP_PER_MAC * float(
        n_moe * geometry.hidden * geometry.num_experts
    )

    bf16_floor_16 = 16
    bf16_floor_8 = 8
    fp8_floor_32 = 32
    fp8_floor_64 = 64

    dt_w8a16 = Dtypes(w_expert=FP8_BYTES, w_dense=2.0, router=2.0, act="a16")
    w8a16_default = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dt_w8a16,
            mxu_lhs_rows_bf16=bf16_floor_16,
            mxu_lhs_rows_fp8=fp8_floor_32,
        )
    }["moe"]
    w8a16_fp8_changed = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dt_w8a16,
            mxu_lhs_rows_bf16=bf16_floor_16,
            mxu_lhs_rows_fp8=fp8_floor_64,
        )
    }["moe"]
    w8a16_bf16_changed = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dt_w8a16,
            mxu_lhs_rows_bf16=bf16_floor_8,
            mxu_lhs_rows_fp8=fp8_floor_32,
        )
    }["moe"]

    assert w8a16_default.strict_fp8_flops == 0.0
    assert w8a16_default.strict_bf16_flops == pytest.approx(
        routed_base * float(bf16_floor_16) + router_base, rel=1e-9
    )
    assert w8a16_fp8_changed.strict_bf16_flops == pytest.approx(
        w8a16_default.strict_bf16_flops, rel=1e-12
    )
    assert w8a16_bf16_changed.strict_bf16_flops == pytest.approx(
        routed_base * float(bf16_floor_8) + router_base, rel=1e-9
    )

    dt_w8a8 = Dtypes(w_expert=FP8_BYTES, w_dense=2.0, router=2.0, act="a8")
    w8a8_default = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dt_w8a8,
            mxu_lhs_rows_bf16=bf16_floor_16,
            mxu_lhs_rows_fp8=fp8_floor_32,
        )
    }["moe"]
    w8a8_bf16_changed = {
        m.name: m
        for m in pass_costs(
            geometry,
            parallel,
            shape,
            dt_w8a8,
            mxu_lhs_rows_bf16=bf16_floor_8,
            mxu_lhs_rows_fp8=fp8_floor_32,
        )
    }["moe"]
    assert w8a8_default.strict_fp8_flops == pytest.approx(
        routed_base * float(fp8_floor_32), rel=1e-9
    )
    assert w8a8_bf16_changed.strict_fp8_flops == pytest.approx(
        w8a8_default.strict_fp8_flops, rel=1e-12
    )


def test_sp_zero_expert_skips_logits_ag_and_linear_state_mixed_io() -> None:
    """Verify SP emits embed_rs, skips logits_ag on dense, tracks linear state."""
    tp_4 = 4
    dense_geom = ModelGeometry(
        hidden=1024,
        num_layers=2,
        layer_types=("full_attention", "full_attention"),
        num_heads=8,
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
        dense_inter=2048,
        first_k_dense_replace=2,
        vocab=32000,
        mtp_layers=0,
    )
    sp_mods = {
        m.name: m
        for m in pass_costs(
            dense_geom,
            Parallel(tp=tp_4, residual="sp", moe_dispatch="allreduce"),
            StepShape(batch=4, rows_per_seq=1, context=128),
            Dtypes(),
        )
    }
    embed_names = [c.name for c in sp_mods["embed"].collectives]
    assert embed_names == ["embed_rs"]
    mlp_coll_names = [c.name for c in sp_mods["mlp"].collectives]
    assert "logits_ag" not in mlp_coll_names

    # Linear attention state IO covers decode seqs and skips unhit prefill prefix reads.
    linear_k_h = 4
    linear_v_h = 8
    linear_kd = 64
    linear_vd = 64
    conv_k = 4
    hybrid_geom = ModelGeometry(
        hidden=1024,
        num_layers=1,
        layer_types=("linear_attention",),
        num_heads=8,
        num_kv_heads=2,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=linear_k_h,
        linear_v_heads=linear_v_h,
        linear_k_dim=linear_kd,
        linear_v_dim=linear_vd,
        conv_kernel=conv_k,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=2048,
        first_k_dense_replace=1,
        vocab=32000,
        mtp_layers=0,
    )
    dtypes = Dtypes(w_dense=2.0, w_aux=2.0, state=4.0, conv=2.0)
    pre_toks = 16
    ctx = 64
    dec_batch = 2

    # Unhit prefill (batch=0, prefix_hit_rate=0.0): 1 state write, zero prefix read.
    unhit_mod = {
        m.name: m
        for m in pass_costs(
            hybrid_geom,
            Parallel(tp=1),
            StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=pre_toks,
                context=ctx,
                prefix_hit_rate=0.0,
            ),
            dtypes,
        )
    }["gdn"]
    # Hit prefill (prefix_hit_rate=1.0): 1 read + 1 write = 2 state transfers.
    hit_mod = {
        m.name: m
        for m in pass_costs(
            hybrid_geom,
            Parallel(tp=1),
            StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=pre_toks,
                context=ctx,
                prefix_hit_rate=1.0,
            ),
            dtypes,
        )
    }["gdn"]
    # Mixed step (batch=2 decode + 16 prefill, state_writes=1): 2*(1+1) + 1 state IOs.
    mixed_mod = {
        m.name: m
        for m in pass_costs(
            hybrid_geom,
            Parallel(tp=1),
            StepShape(
                batch=dec_batch,
                rows_per_seq=1,
                prefill_tokens=pre_toks,
                context=ctx,
                prefix_hit_rate=0.0,
                state_writes=1,
            ),
            dtypes,
        )
    }["gdn"]
    qkv_r = 2 * linear_k_h * linear_kd + linear_v_h * linear_vd
    one_state_bytes = (
        float(linear_v_h * linear_kd * linear_vd) * dtypes.state
        + float(qkv_r * (conv_k - 1)) * dtypes.conv
    )
    tol = 1e-12
    assert (hit_mod.hbm_bytes - unhit_mod.hbm_bytes) == pytest.approx(
        one_state_bytes, rel=tol
    )
    expected_mixed_extra_io = float(dec_batch * 2) * one_state_bytes
    assert (mixed_mod.hbm_bytes - unhit_mod.hbm_bytes) == pytest.approx(
        expected_mixed_extra_io, rel=tol
    )


_ZERO_FP8_TEST_CTX = 128


def test_pass_costs_and_combine_modules_on_zero_fp8_chip_with_fp8_kv() -> None:
    """Verify pass_costs and combine_modules handle FP8 KV on a chip without FP8."""
    zero_fp8_chip = dc_replace(CHIPS["tpu7x"], name="zero_fp8_custom", fp8_flops=0.0)
    assert zero_fp8_chip.fp8_flops == 0.0
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    parallel = Parallel(tp=1)
    mods = pass_costs(
        geometry,
        parallel,
        StepShape(batch=1, rows_per_seq=1, context=_ZERO_FP8_TEST_CTX),
        Dtypes(w_dense=BF16_BYTES, w_expert=BF16_BYTES, kv=FP8_BYTES),
        chip=zero_fp8_chip,
    )
    assert all(module.strict_fp8_flops == 0.0 for module in mods)
    floor_result = combine_modules(mods, zero_fp8_chip, parallel=parallel)
    assert floor_result.hard_floor_s > 0.0


def test_nope_mla_zero_rope_dim_and_compress_ratios() -> None:
    """Verify NoPE-MLA costing with zero rope dim and compression ratio."""
    nope_mla_cfg = {
        "model_type": "glm_moe_dsa",
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "layer_types": ["mla"] * 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 0,
        "v_head_dim": 128,
        "intermediate_size": 8192,
        "vocab_size": 64000,
    }
    geom_uncomp = _from_hf_config_dry_run(nope_mla_cfg)
    assert geom_uncomp.qk_rope_head_dim == 0
    geom_comp = _from_hf_config_dry_run(
        {**nope_mla_cfg, "compress_ratios": [4.0, 0.5, 1.0, 1.0]}
    )
    assert geom_comp.compress_ratios == (4.0, 0.5, 1.0, 1.0)
    parallel = Parallel(tp=4)
    dtypes = Dtypes(kv=1.0)
    shape = StepShape(batch=4, rows_per_seq=1, context=4096)
    mods_uncomp = modules_by_name(geom_uncomp, parallel, shape, dtypes)
    mods_comp = modules_by_name(geom_comp, parallel, shape, dtypes)
    mods_ctx0 = modules_by_name(
        geom_uncomp, parallel, StepShape(batch=4, rows_per_seq=1, context=0), dtypes
    )
    kv_traffic_uncomp = mods_uncomp["mla"].hbm_bytes - mods_ctx0["mla"].hbm_bytes
    kv_traffic_comp = mods_comp["mla"].hbm_bytes - mods_ctx0["mla"].hbm_bytes
    assert kv_traffic_comp == pytest.approx(kv_traffic_uncomp * (2.75 / 4.0), rel=1e-09)
    bd_uncomp = hbm_breakdown_per_core_bytes(
        geom_uncomp, dtypes, parallel, SeqKvLayout(4, 4096)
    )
    bd_comp = hbm_breakdown_per_core_bytes(
        geom_comp, dtypes, parallel, SeqKvLayout(4, 4096)
    )
    assert bd_comp.kv == pytest.approx(bd_uncomp.kv * (2.75 / 4.0), rel=1e-09)
    with pytest.raises(ValueError, match="compress_ratios"):
        _from_hf_config_dry_run({**nope_mla_cfg, "compress_ratios": [2.0, 2.0]})
    with pytest.raises(ValueError, match="compress_ratios"):
        _from_hf_config_dry_run(
            {**nope_mla_cfg, "compress_ratios": [2.0, 0.0, 1.0, 1.0]}
        )
    with pytest.raises(ValueError, match="qk_rope_head_dim"):
        pass_costs(
            _from_hf_config_dry_run({**nope_mla_cfg, "qk_rope_head_dim": -1}),
            parallel,
            shape,
            dtypes,
        )
    with pytest.raises(ValueError, match="qk_rope_head_dim"):
        hbm_breakdown_per_core_bytes(
            _from_hf_config_dry_run({**nope_mla_cfg, "qk_rope_head_dim": -1}),
            dtypes,
            parallel,
            SeqKvLayout(1, 1024),
        )


def test_sparse_moe_matmul_tile_duty_cycle() -> None:
    """Verify systolic matrix-tile duty cycle scaling on sparse MoE."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    parallel = Parallel(tp=8)
    dtypes = Dtypes(w_expert=1.0, act="a8")
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    mods_unpad = {
        module.name: module
        for module in pass_costs(geometry, parallel, shape, dtypes, mxu_m_tile=1)
    }
    mods_pad = {
        module.name: module
        for module in pass_costs(geometry, parallel, shape, dtypes, mxu_m_tile=256)
    }
    assert mods_pad["moe"].hbm_bytes == pytest.approx(
        mods_unpad["moe"].hbm_bytes, rel=1e-12
    )
    shared_fp8 = 2.0 * 1.0 * float(60 * 3 * 4096 * (1024 // 8))
    routed_unpad = mods_unpad["moe"].fp8_flops - shared_fp8
    routed_pad = mods_pad["moe"].fp8_flops - shared_fp8
    assert routed_pad == pytest.approx(routed_unpad * 256.0, rel=1e-09)
    assert routed_pad < routed_unpad * 256.0 * (20.0 / 10.0)
    parallel_ep = Parallel(tp=8, ep=8, moe="ep")
    ep_unpad = {
        module.name: module
        for module in pass_costs(geometry, parallel_ep, shape, dtypes, mxu_m_tile=1)
    }
    ep_pad = {
        module.name: module
        for module in pass_costs(geometry, parallel_ep, shape, dtypes, mxu_m_tile=256)
    }
    ep_routed_unpad = ep_unpad["moe"].fp8_flops - shared_fp8
    ep_routed_pad = ep_pad["moe"].fp8_flops - shared_fp8
    assert ep_routed_pad == pytest.approx(ep_routed_unpad * 256.0, rel=1e-09)


def test_block_parallel_sp_collectives_follow_physics_minimum() -> None:
    """Verify block-parallel SP residual fusion and cross-EP local routing floor."""
    config = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "full_attention"],
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 1024,
        "intermediate_size": 4096,
        "vocab_size": 32000,
        "block_parallel": 2,
    }
    geometry = _from_hf_config_dry_run(config)
    shape = StepShape(batch=1, rows_per_seq=4)
    dtypes = Dtypes()
    par_tp = Parallel(tp=8, residual="replicated", moe="tp_slice")
    costs_tp = modules_by_name(geometry, par_tp, shape, dtypes)
    assert "out_ar" in {coll.name for coll in costs_tp["gqa"].collectives}
    assert "moe_ar" not in {coll.name for coll in costs_tp["moe"].collectives}
    par_sp = Parallel(tp=8, ep=8, residual="sp", moe="ep", moe_dispatch="allreduce")
    costs_sp = modules_by_name(geometry, par_sp, shape, dtypes)
    assert "out_rs" not in {coll.name for coll in costs_sp["gqa"].collectives}
    par_local_ep = Parallel(
        tp=8, ep=8, residual="sp", moe="ep", moe_dispatch="a2a_push"
    )
    costs_local = modules_by_name(geometry, par_local_ep, shape, dtypes)
    assert not costs_local["moe"].collectives
    par_remote_ep = Parallel(
        tp=8, dp=2, ep=16, residual="sp", moe="ep", moe_dispatch="a2a_push"
    )
    costs_remote = modules_by_name(geometry, par_remote_ep, shape, dtypes)
    assert {"dispatch_push", "combine_push"}.issubset(
        {coll.name for coll in costs_remote["moe"].collectives}
    )


def test_moe_strict_collectives_chip_pigeonhole_zero_offchip_on_glm52_ep64() -> None:
    """Verify chip-level pigeonhole MoE push emits zero off-chip ICI when local."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = CHIPS["tpu7x"]
    shape = StepShape(batch=32, rows_per_seq=1, context=4096)
    parallel_ep64 = Parallel(tp=1, dp=64, ep=64, moe="ep")
    moe_mod = modules_by_name(bundle.geometry, parallel_ep64, shape, bundle.dtypes)[
        "moe"
    ]
    assert moe_mod.strict_collectives is not None
    strict_names = {coll.name for coll, _ in moe_mod.strict_collectives}
    assert "dispatch_d2d_push" in strict_names
    assert "dispatch_vertex_push" not in strict_names
    assert "combine_vertex_push" not in strict_names
    floor_ep64 = step_floor(
        bundle.geometry,
        chip,
        parallel_ep64,
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=TOPOLOGIES["2x4x4"]),
    )
    assert all(val == 0.0 for val in floor_ep64.link_load.vertex_mask_bytes)
    assert floor_ep64.link_load.d2d_bytes > 0.0

    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    parallel_ep128 = Parallel(tp=1, dp=128, ep=128, moe="ep")
    qwen_moe = modules_by_name(
        qwen_bundle.geometry, parallel_ep128, shape, qwen_bundle.dtypes
    )["moe"]
    assert qwen_moe.strict_collectives is not None
    assert "dispatch_vertex_push" in {
        coll.name for coll, _ in qwen_moe.strict_collectives
    }
    floor_ep128 = step_floor(
        qwen_bundle.geometry,
        chip,
        parallel_ep128,
        shape,
        FloorOptions(dtypes=qwen_bundle.dtypes, topology=TOPOLOGIES["4x4x4"]),
    )
    assert floor_ep128.coll_bound_s > 0.0
    assert floor_ep128.coll_bound_s < floor_ep128.chain_s


def test_pass_costs_rejects_tp_exceeding_num_heads() -> None:
    """Verify pass_costs fails closed when TP exceeds attention query heads."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    with pytest.raises(ValueError, match=r"exceeds geometry\.num_heads"):
        pass_costs(
            bundle.geometry,
            Parallel(tp=64),
            StepShape(batch=1, rows_per_seq=1, context=128),
            bundle.dtypes,
        )


def test_dsa_indexer_short_decode_zero_kcache_and_prefill_kcache_reads() -> None:
    """Verify DSA decode omits indexer K-cache when ctx <= topk and prefill adds it."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    parallel = Parallel(tp=8)
    ctx_short = 1024
    assert ctx_short <= bundle.geometry.index_topk
    dsa_short = modules_by_name(
        bundle.geometry,
        parallel,
        StepShape(batch=4, rows_per_seq=1, context=ctx_short),
        bundle.dtypes,
    )["dsa"]
    dsa_zero = modules_by_name(
        bundle.geometry,
        parallel,
        StepShape(batch=4, rows_per_seq=1, context=0),
        bundle.dtypes,
    )["dsa"]
    expected_latent_kv_only = (
        float(bundle.geometry.num_layers * 4 * ctx_short)
        * float(bundle.geometry.kv_lora_rank + bundle.geometry.qk_rope_head_dim)
        * bundle.dtypes.kv
    )
    assert (dsa_short.strict_hbm_bytes - dsa_zero.strict_hbm_bytes) == pytest.approx(
        expected_latent_kv_only, rel=1e-9
    )

    prefill_len = bundle.geometry.index_topk + 1024
    dsa_prefill_long = modules_by_name(
        bundle.geometry,
        parallel,
        StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=prefill_len),
        bundle.dtypes,
    )["dsa"]
    dsa_prefill_short = modules_by_name(
        bundle.geometry,
        parallel,
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=bundle.geometry.index_topk,
        ),
        bundle.dtypes,
    )["dsa"]
    idx_full_layers = float(bundle.geometry.indexer_types.count("full"))
    expected_prefill_idx_kv = (
        idx_full_layers
        * float(prefill_len)
        * float(bundle.geometry.index_head_dim)
        * bundle.dtypes.kv
    )
    expected_latent_delta = (
        float(bundle.geometry.num_layers * 1024)
        * float(bundle.geometry.kv_lora_rank + bundle.geometry.qk_rope_head_dim)
        * bundle.dtypes.kv
    )
    assert (
        dsa_prefill_long.strict_hbm_bytes - dsa_prefill_short.strict_hbm_bytes
    ) == pytest.approx(expected_latent_delta + expected_prefill_idx_kv, rel=1e-9)


def test_kv_bytes_per_token_per_layer_head_dim_64_align_64_never_below_unpadded() -> (
    None
):
    """Verify KV packing never drops V when head_dim equals physical alignment."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geom_hd64 = dc_replace(bundle.geometry, head_dim=64, num_kv_heads=2)
    chip_align64 = dc_replace(CHIPS["tpu7x"], physical_alignment_elems=64)
    parallel = Parallel(tp=1)
    dtypes = Dtypes(kv=BF16_BYTES)
    phys = kv_bytes_per_token_per_layer(
        geom_hd64, dtypes, parallel, "full_attention", physical=True, chip=chip_align64
    )
    unpadded = kv_bytes_per_token_per_layer(
        geom_hd64, dtypes, parallel, "full_attention", physical=False, chip=chip_align64
    )
    assert phys >= unpadded
    assert phys == pytest.approx(unpadded, rel=1e-12)


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_a4_activation_wire_comm_never_exceeds_a8_across_locked_fixtures(
    fixture_name: str,
) -> None:
    """Verify W4A4 (a4) communication bounds never exceed FP8 (a8) on all fixtures."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    shape = StepShape(batch=8, rows_per_seq=1, context=2048)
    floor_a4 = step_floor(
        bundle.geometry,
        chip,
        parallel,
        shape,
        FloorOptions(
            dtypes=dc_replace(bundle.dtypes, act="a4"),
            topology=TOPOLOGIES["2x2x1"],
        ),
    )
    floor_a8 = step_floor(
        bundle.geometry,
        chip,
        parallel,
        shape,
        FloorOptions(
            dtypes=dc_replace(bundle.dtypes, act="a8"),
            topology=TOPOLOGIES["2x2x1"],
        ),
    )
    assert floor_a4.coll_bound_s <= floor_a8.coll_bound_s + 1e-12
    assert floor_a4.chain_s <= floor_a8.chain_s + 1e-12
    assert floor_a4.ici_s <= floor_a8.ici_s + 1e-12
    with pytest.raises(ValueError, match="Unsupported activation mode"):
        activation_wire_bytes("a32")


def test_format_layout_label_accepts_layout_axes_and_parallel() -> None:
    """Verify format_layout_label formats LayoutAxes and Parallel consistently."""
    assert format_layout_label(LayoutAxes()) == "TP1"
    assert (
        format_layout_label(LayoutAxes(tp=4, dp=2, ep=8, pp=2, pcp=2, kv_split=4))
        == "TP4 x DP2 x EP8 x PP2 x PCP2 x DCP4"
    )
    assert format_layout_label(Parallel(tp=8, ep=8, kv_split=2)) == "TP8 x EP8 x DCP2"


def _derive_expected_kv_per_tok(
    geom: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
) -> tuple[float, float]:
    """Derive unpadded (base_kv_per_tok, mtp_kv_per_tok) from geometry and dtypes."""
    counts = count_layer_types(geom)
    pp_stage_frac = (
        float(math.ceil(geom.num_layers / max(1, parallel.pp))) / float(geom.num_layers)
        if parallel.pp > 1
        else 1.0
    )
    kv_div = float(max(1, parallel.kv_split) * max(1, parallel.pcp))
    if geom.kv_lora_rank > 0:
        latent_b = float(geom.kv_lora_rank + geom.qk_rope_head_dim) * dtypes.kv
        idx_b = (
            float(geom.index_head_dim) * dtypes.kv
            if (geom.index_topk > 0 and geom.index_head_dim > 0)
            else 0.0
        )
        n_full_idx = (
            float(geom.indexer_types.count("full"))
            if geom.indexer_types
            else counts.eff_dsa
        )
        base_layer_sum = counts.eff_mla * latent_b + n_full_idx * idx_b
        mtp_layer_b = latent_b + (0.0 if geom.index_share_for_mtp_iteration else idx_b)
    else:
        gqa_hd = geom.global_head_dim if geom.global_head_dim > 0 else geom.head_dim
        kv_heads = max(1, geom.num_kv_heads // max(1, parallel.tp))
        layer_kv_b = float(2 * kv_heads * gqa_hd) * dtypes.kv
        base_layer_sum = counts.eff_gqa * layer_kv_b
        mtp_layer_b = layer_kv_b
    base_kv_tok = base_layer_sum * pp_stage_frac / kv_div
    mtp_kv_tok = float(geom.mtp_layers) * mtp_layer_b / kv_div
    return base_kv_tok, mtp_kv_tok


def test_mtp_kv_allocated_when_spec_active() -> None:
    """Verify MTP KV cache bytes are allocated iff speculative decoding is active."""
    ctx_len = 1000
    tp_eight = 8
    tp_four = 4
    pp_two = 2
    kv_split_two = 2
    pcp_two = 2
    for fixture_name in ("qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"):
        bundle = load_locked_bundle(fixture_name)
        geom = bundle.geometry
        dtypes = bundle.dtypes
        par_tp8 = Parallel(tp=tp_eight)
        base_kv_tok, mtp_kv_tok = _derive_expected_kv_per_tok(geom, dtypes, par_tp8)
        kv_without, _ = kv_bytes_per_core_parts(
            geom, dtypes, par_tp8, ctx_len, physical=False, include_mtp_kv=False
        )
        kv_with, _ = kv_bytes_per_core_parts(
            geom, dtypes, par_tp8, ctx_len, physical=False, include_mtp_kv=True
        )
        assert kv_without == pytest.approx(base_kv_tok, rel=1e-9)
        assert kv_with == pytest.approx(base_kv_tok + mtp_kv_tok, rel=1e-9)

        bd_without = hbm_breakdown_per_core_bytes(
            geom, dtypes, par_tp8, SeqKvLayout(1, ctx_len, include_mtp_kv=False)
        )
        bd_with = hbm_breakdown_per_core_bytes(
            geom, dtypes, par_tp8, SeqKvLayout(1, ctx_len, include_mtp_kv=True)
        )
        assert (bd_with.kv - bd_without.kv) == pytest.approx(
            float(ctx_len) * mtp_kv_tok, rel=1e-9
        )

        # MTP resides on last PP stage (no PP division), sharded by kv_split * pcp.
        for par_scaled in (
            Parallel(tp=tp_four, pp=pp_two, kv_split=kv_split_two),
            Parallel(tp=tp_four, pp=pp_two, kv_split=kv_split_two, pcp=pcp_two),
        ):
            exp_base_scaled, exp_mtp_scaled = _derive_expected_kv_per_tok(
                geom, dtypes, par_scaled
            )
            kv_scaled_without, _ = kv_bytes_per_core_parts(
                geom, dtypes, par_scaled, ctx_len, physical=False, include_mtp_kv=False
            )
            kv_scaled_with, _ = kv_bytes_per_core_parts(
                geom, dtypes, par_scaled, ctx_len, physical=False, include_mtp_kv=True
            )
            assert kv_scaled_without == pytest.approx(exp_base_scaled, rel=1e-9)
            assert (kv_scaled_with - kv_scaled_without) == pytest.approx(
                exp_mtp_scaled, rel=1e-9
            )

    glm = load_locked_bundle("glm_5_2_fp8.json")
    unshared_geom = dc_replace(glm.geometry, index_share_for_mtp_iteration=False)
    par_unshared = Parallel(tp=tp_four, pp=pp_two, kv_split=kv_split_two, pcp=pcp_two)
    exp_unshared_base, exp_unshared_mtp = _derive_expected_kv_per_tok(
        unshared_geom, glm.dtypes, par_unshared
    )
    kv_unshared_off, _ = kv_bytes_per_core_parts(
        unshared_geom,
        glm.dtypes,
        par_unshared,
        ctx_len,
        physical=False,
        include_mtp_kv=False,
    )
    kv_unshared_on, _ = kv_bytes_per_core_parts(
        unshared_geom,
        glm.dtypes,
        par_unshared,
        ctx_len,
        physical=False,
        include_mtp_kv=True,
    )
    assert kv_unshared_off == pytest.approx(exp_unshared_base, rel=1e-9)
    assert (kv_unshared_on - kv_unshared_off) == pytest.approx(
        exp_unshared_mtp, rel=1e-9
    )
    assert (
        exp_unshared_mtp
        > (_derive_expected_kv_per_tok(glm.geometry, glm.dtypes, par_unshared)[1])
    )

    q35 = load_locked_bundle("qwen3_5_397b_fp8.json")
    q35_base_tp8, q35_mtp_tp8 = _derive_expected_kv_per_tok(
        q35.geometry, q35.dtypes, Parallel(tp=tp_eight)
    )
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    base_scen = TrafficScenario(
        name="mtp-kv-off",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
        spec_tokens=None,
    )
    spec_scen = dc_replace(base_scen, name="mtp-kv-on", accept_len=2.5, spec_tokens=3)
    plan_off = solve_serving_plan(
        q35.geometry,
        q35.dtypes,
        chip,
        base_scen,
        SolveOptions(
            mode="mixed",
            hbm_reserve_gb=25.0,
            topologies=(topo,),
            compute_crossovers=False,
        ),
    )
    plan_on = solve_serving_plan(
        q35.geometry,
        q35.dtypes,
        chip,
        spec_scen,
        SolveOptions(
            mode="mixed",
            hbm_reserve_gb=25.0,
            topologies=(topo,),
            compute_crossovers=False,
        ),
    )
    pt_off = next(
        p
        for p in plan_off.candidates
        if p.decode_pool.tp == tp_eight
        and p.decode_pool.ep == 1
        and p.decode_pool.kv_split == 1
        and p.decode_pool.pp == 1
    )
    pt_on = next(
        p
        for p in plan_on.candidates
        if p.decode_pool.tp == tp_eight
        and p.decode_pool.ep == 1
        and p.decode_pool.kv_split == 1
        and p.decode_pool.pp == 1
    )
    assert pt_off.kv_cache_capacity_tokens is not None
    assert pt_on.kv_cache_capacity_tokens is not None
    assert pt_on.kv_cache_capacity_tokens < pt_off.kv_cache_capacity_tokens
    ratio = float(pt_on.kv_cache_capacity_tokens) / float(
        pt_off.kv_cache_capacity_tokens
    )
    expected_ratio = q35_base_tp8 / (q35_base_tp8 + q35_mtp_tp8)
    assert ratio == pytest.approx(expected_ratio, rel=1e-2)


def test_sparse_cached_prefill_strict_kv_bounded_by_topk() -> None:
    """Verify sparse cached prefill strict KV HBM uses min(cached_prefix, topk)."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    geom = bundle.geometry
    dtypes = bundle.dtypes
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    ctx_tokens = 131072
    sh_decode = StepShape(batch=1, rows_per_seq=1, context=ctx_tokens)
    sh_zero = StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=0)

    mod_dec = modules_by_name(geom, parallel, sh_decode, dtypes, chip=chip)["dsa"]
    mod_zero = modules_by_name(geom, parallel, sh_zero, dtypes, chip=chip)["dsa"]
    dec_kv_strict = mod_dec.strict_hbm_bytes - mod_zero.strict_hbm_bytes

    n_idx = geom.indexer_types.count("full")
    b_latent_min = float(geom.kv_lora_rank + geom.qk_rope_head_dim) * dtypes.kv
    b_idx_min = float(geom.index_head_dim) * dtypes.kv
    max_prefill_to_decode_ratio = 1.01
    topk = geom.index_topk
    cases = (
        (topk // 2, 1),
        (topk // 2, 64),
        (topk, 1),
        (topk + 1, 1),
        (2 * topk, 128),
        (ctx_tokens, 1),
        (ctx_tokens, 128),
    )

    for case_ctx, chunk in cases:
        sh_cached_pre = StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=case_ctx,
            prefix_hit_rate=1.0 - float(chunk) / float(case_ctx),
        )
        mod_pre = modules_by_name(geom, parallel, sh_cached_pre, dtypes, chip=chip)[
            "dsa"
        ]
        pre_kv_strict = mod_pre.strict_hbm_bytes - mod_zero.strict_hbm_bytes
        cached_prefix = case_ctx - chunk
        # First query of the chunk sees at most min(cached_prefix, index_topk) prior
        # latent tokens (before adding its own chunk tokens).
        expected_latent = (
            float(geom.num_layers)
            * float(min(cached_prefix, topk) + chunk)
            * b_latent_min
        )
        expected_idx = (
            float(n_idx) * float(cached_prefix + chunk) * b_idx_min
            if case_ctx > topk
            else 0.0
        )
        assert pre_kv_strict == pytest.approx(expected_latent + expected_idx, rel=1e-12)
        if case_ctx == ctx_tokens and chunk == 1:
            assert pre_kv_strict <= dec_kv_strict * max_prefill_to_decode_ratio


def test_dcp_cached_prefill_merge_emits_q_ag() -> None:
    """Verify DCP cached-prefill output merge emits dcp_q_ag alongside lse and out."""
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, kv_split=4, kv_merge="ag_rs", moe="ep")
    ctx_tokens = 131072
    uncached_tokens = 128
    shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=ctx_tokens,
        prefix_hit_rate=1.0 - float(uncached_tokens) / float(ctx_tokens),
    )
    for fname in ("qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"):
        bundle = load_locked_bundle(fname)
        counts: dict[str, int] = {}
        for mod in pass_costs(
            bundle.geometry, parallel, shape, bundle.dtypes, chip=chip
        ):
            for coll, cnt in mod.unique_collectives or ():
                counts[coll.name] = counts.get(coll.name, 0) + cnt
        assert counts.get("dcp_out_rs", 0) > 0
        assert counts.get("dcp_q_ag", 0) == counts["dcp_out_rs"]
        assert counts.get("dcp_lse_ag", 0) == counts["dcp_out_rs"]


def test_dsa_indexshare_prefix_collectives_split_indexer_layers() -> None:
    """Verify GLM-5.2 IndexShare prices indexer prefix collectives on 21 layers only."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, pcp=2, moe="ep")
    shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        prefill_tokens=4096,
        prefix_hit_rate=0.5,
    )
    dsa = modules_by_name(bundle.geometry, parallel, shape, bundle.dtypes, chip=chip)[
        "dsa"
    ]
    pcp_payload = sum(
        coll.payload * cnt
        for coll, cnt in (dsa.unique_collectives or ())
        if coll.name == "pcp_kv_ag"
    )
    pcp_calls = sum(
        cnt for coll, cnt in (dsa.unique_collectives or ()) if coll.name == "pcp_kv_ag"
    )
    n_dsa = bundle.geometry.num_layers
    n_idx = bundle.geometry.indexer_types.count("full")
    b_latent = (
        float(bundle.geometry.kv_lora_rank + bundle.geometry.qk_rope_head_dim)
        * bundle.dtypes.kv
    )
    b_idx = float(bundle.geometry.index_head_dim) * bundle.dtypes.kv
    expected_payload = float(4096) * (n_dsa * b_latent + n_idx * b_idx)
    assert pcp_calls == n_dsa
    assert pcp_payload == pytest.approx(expected_payload, rel=1e-9)


def test_pass_costs_default_mxu_tile_preserves_strict_le_nominal() -> None:
    """Verify pass_costs default mxu_m_tile=1 keeps strict FLOPs <= nominal FLOPs."""
    b, chip = load_locked_bundle("qwen3_5_397b_fp8.json"), CHIPS["tpu7x"]
    g, par = b.geometry, Parallel(tp=8, ep=8, moe="ep")
    sh = StepShape(batch=1, rows_per_seq=1, context=8192)
    mods = pass_costs(g, par, sh, b.dtypes, chip=chip)
    bf16_dt = dc_replace(b.dtypes, w_expert=BF16_BYTES, w_expert_dtype="bf16")
    bf16_mods = pass_costs(g, par, sh, bf16_dt, chip=chip)
    for dt, ms in ((b.dtypes, mods), (bf16_dt, bf16_mods)):
        assert ms == pass_costs(
            g, par, sh, dt, chip=chip, mxu_lhs_rows_bf16=1, mxu_lhs_rows_fp8=1
        )
    lhs = chip.mxu_lhs_rows_bf16
    chip_mods = pass_costs(g, par, sh, bf16_dt, chip=chip, mxu_lhs_rows_bf16=lhs)
    fp8_moe = next(m for m in mods if m.name == "moe")
    bf16_moe = next(m for m in bf16_mods if m.name == "moe")
    bf16_chip_moe = next(m for m in chip_mods if m.name == "moe")
    assert fp8_moe.strict_fp8_flops <= fp8_moe.fp8_flops
    assert bf16_moe.strict_bf16_flops < bf16_chip_moe.strict_bf16_flops
    assert bf16_moe.strict_bf16_flops <= bf16_moe.bf16_flops
    floor = combine_modules(mods, chip, parallel=par)
    assert floor.matmul_bound_s <= floor.matmul_s


def test_indexer_score_flops_dcp_and_continuous_strict_heads() -> None:
    """Verify DSA indexer score FLOPs scale by 1/kv_split and continuous h/tp."""
    b, chip = load_locked_bundle("glm_5_2_fp8.json"), CHIPS["tpu7x"]
    dt = dc_replace(b.dtypes, kv=BF16_BYTES, kv_dtype="bf16")
    sh_dec = StepShape(batch=4, rows_per_seq=1, context=32768)
    sh_zero = StepShape(batch=4, rows_per_seq=1, context=1)

    def _dsa_delta(geom: ModelGeometry, par: Parallel) -> tuple[float, float]:
        """Return context-delta nominal and strict DSA FP8 FLOPs."""
        hi = modules_by_name(geom, par, sh_dec, dt, chip=chip)["dsa"]
        lo = modules_by_name(geom, par, sh_zero, dt, chip=chip)["dsa"]
        return hi.fp8_flops - lo.fp8_flops, hi.strict_fp8_flops - lo.strict_fp8_flops

    e1, s1 = _dsa_delta(b.geometry, Parallel(tp=8, ep=8, moe="ep"))
    e8, s8 = _dsa_delta(b.geometry, Parallel(tp=8, ep=8, kv_split=8, moe="ep"))
    dcp, small_geom = 8.0, dc_replace(b.geometry, index_n_heads=4)
    t1, _ = _dsa_delta(small_geom, Parallel(tp=1, ep=1, moe="tp_slice"))
    _, st8 = _dsa_delta(small_geom, Parallel(tp=8, ep=1, moe="tp_slice"))
    for got, ref in ((e8, e1), (s8, s1), (st8, t1)):
        assert got == pytest.approx(ref / dcp, rel=1e-6)


def test_parallel_rejects_invalid_enum_strings() -> None:
    """Verify Parallel.__post_init__ fails closed on invalid string enum values."""
    bad_moe: Any = "ep_all2all"
    with pytest.raises(ValueError, match="moe"):
        Parallel(tp=8, ep=8, moe=bad_moe)
    bad_residual: Any = "seq_parallel"
    with pytest.raises(ValueError, match="residual"):
        Parallel(tp=8, residual=bad_residual)
    bad_dispatch: Any = "push_only"
    with pytest.raises(ValueError, match="moe_dispatch"):
        Parallel(tp=8, moe_dispatch=bad_dispatch)
    bad_merge: Any = "allgather"
    with pytest.raises(ValueError, match="kv_merge"):
        Parallel(tp=8, kv_merge=bad_merge)


def test_kda_pass_costs_cached_prefix_matches_direct() -> None:
    """Verify pass_costs exercises _kda_cached at cached_prefix == 1 vs 0."""
    chip = CHIPS["tpu7x"]
    qwen = load_locked_bundle("qwen3_5_397b_fp8.json")
    kda_geom = dc_replace(
        qwen.geometry,
        num_layers=4,
        layer_types=("kda", "kda", "full_attention", "kda"),
    )
    par = Parallel(tp=4, dp=2, ep=4, pp=2, moe="ep", ranks_per_chip=chip.cores_per_chip)
    n_kda = count_layer_types(kda_geom).kda
    results: list[ModuleCost] = []
    for prefill, hit_rate, cached, eff, batch, rps in (
        (2, 0.5, 1, 1, 0, 0),
        (1, 0.0, 0, 1, 0, 0),
        (2, 0.0, 0, 2, 0, 0),
        (4, 0.5, 2, 2, 0, 0),
        (2, 0.5, 1, 1, 1, 1),
    ):
        shape = StepShape(
            batch=batch,
            rows_per_seq=rps,
            context=prefill,
            prefill_tokens=prefill,
            prefix_hit_rate=hit_rate,
        )
        got = {
            mod.name: mod
            for mod in pass_costs(kda_geom, par, shape, qwen.dtypes, chip=chip)
        }["kda"]
        ctx = _StepContext(
            rows=float(batch * rps + eff),
            decode_rows=batch * rps,
            eff_prefill=eff,
            cached_prefix=cached,
            pp_scale=0.5,
            context=prefill,
            batch=batch,
            rows_per_seq=rps,
            state_writes=1,
            chip=chip,
        )
        assert got == _compute_kda_cost(kda_geom, par, qwen.dtypes, ctx, n_kda=n_kda)
        results.append(got)
    assert results[0].hbm_bytes > results[1].hbm_bytes
    assert results[0].hbm_bytes > results[2].hbm_bytes
    assert results[3].hbm_bytes == results[0].hbm_bytes


def test_component_caches_match_direct_compute() -> None:
    """Verify all 5 component caches equal direct uncached compute with full ctx."""
    chip = CHIPS["tpu7x"]
    fp8_ratio = chip.fp8_flops / chip.bf16_flops
    activation_model = ExpertActivationModel()
    qwen = load_locked_bundle("qwen3_5_397b_fp8.json")
    glm = load_locked_bundle("glm_5_2_fp8.json")
    kda_geom = dc_replace(
        qwen.geometry,
        num_layers=4,
        layer_types=("kda", "kda", "full_attention", "kda"),
        ple_dim=256,
        ple_layer_ids=(0, 2),
        hc_mult=4,
        hc_lowrank=128,
    )
    eff_parallel = Parallel(
        tp=4,
        dp=2,
        ep=4,
        pp=2,
        moe="ep",
        ranks_per_chip=chip.cores_per_chip,
    )
    sp_parallel = dc_replace(eff_parallel, residual="sp")
    pp_scale = 0.5
    batch = 4
    rows_per_seq = 2
    decode_rows = batch * rows_per_seq
    eff_prefill = 128
    rows = float(decode_rows + eff_prefill)
    state_writes = 1
    full_ctx = _StepContext(
        rows=rows,
        decode_rows=decode_rows,
        eff_prefill=eff_prefill,
        cached_prefix=512,
        pp_scale=pp_scale,
        context=4096,
        batch=batch,
        rows_per_seq=rows_per_seq,
        state_writes=state_writes,
        shared_prefix_tokens=256,
        mxu_m_tile=chip.mxu_m_tile,
        mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
        mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
        fp8_to_bf16_ratio=fp8_ratio,
        activation_model=activation_model,
        unpadded_linear=False,
        chip=chip,
    )
    zero_prefix_ctx = dc_replace(full_ctx, cached_prefix=0)

    # 1. _embed_mod_cached (both replicated and SP residuals)
    for par in (eff_parallel, sp_parallel):
        emb_colls, emb_ucolls = _repeat_colls(
            _embed_collectives(rows, qwen.geometry.hidden, par), 1
        )
        direct_embed = ModuleCost(
            name="embed",
            hbm_bytes=0.0,
            fp8_flops=0.0,
            bf16_flops=0.0,
            collectives=emb_colls,
            unique_collectives=emb_ucolls,
            vector_flops=0.0,
            strict_vector_flops=0.0,
        )
        assert _embed_mod_cached(rows, qwen.geometry.hidden, par) == direct_embed

    # 2. _moe_mlp_cached (exercises both dense MLP and routed MoE)
    moe_key = (
        pp_scale,
        rows,
        decode_rows,
        eff_prefill,
        rows_per_seq,
        chip.mxu_m_tile,
        chip.mxu_lhs_rows_bf16,
        chip.mxu_lhs_rows_fp8,
        fp8_ratio,
        activation_model,
        False,
        chip,
    )
    cached_moe = _moe_mlp_cached(glm.geometry, eff_parallel, glm.dtypes, moe_key)
    direct_moe = tuple(
        _compute_moe_mlp_costs(glm.geometry, eff_parallel, glm.dtypes, full_ctx)
    )
    assert [mod.name for mod in cached_moe] == ["mlp", "moe"]
    assert cached_moe == direct_moe

    # 3. _gdn_cached (cached_prefix > 1 vs cached_prefix == 0)
    n_gdn = count_layer_types(qwen.geometry).gdn
    for ctx in (full_ctx, zero_prefix_ctx):
        gdn_key = (
            pp_scale,
            rows,
            eff_prefill,
            ctx.cached_prefix > 0,
            batch,
            rows_per_seq,
            state_writes,
            chip,
        )
        assert _gdn_cached(
            qwen.geometry, eff_parallel, qwen.dtypes, gdn_key, n_gdn
        ) == _compute_gdn_cost(
            qwen.geometry, eff_parallel, qwen.dtypes, ctx, n_gdn=n_gdn
        )
    assert (
        _compute_gdn_cost(
            qwen.geometry, eff_parallel, qwen.dtypes, full_ctx, n_gdn=n_gdn
        ).hbm_bytes
        > _compute_gdn_cost(
            qwen.geometry, eff_parallel, qwen.dtypes, zero_prefix_ctx, n_gdn=n_gdn
        ).hbm_bytes
    )

    # 4. _kda_cached (cached_prefix > 1 vs cached_prefix == 0)
    n_kda = count_layer_types(kda_geom).kda
    for ctx in (full_ctx, zero_prefix_ctx):
        kda_key = (
            pp_scale,
            rows,
            eff_prefill,
            ctx.cached_prefix > 0,
            batch,
            rows_per_seq,
            state_writes,
            chip,
        )
        assert _kda_cached(
            kda_geom, eff_parallel, qwen.dtypes, kda_key, n_kda
        ) == _compute_kda_cost(kda_geom, eff_parallel, qwen.dtypes, ctx, n_kda=n_kda)

    # 5. _tail_non_attn_cached (exercises PLE, HC low-rank, and LM head + PP)
    for include_lm_head in (True, False):
        tail_parts = [
            _compute_ple_cost(kda_geom, eff_parallel, qwen.dtypes, full_ctx),
            _compute_hc_lowrank_cost(
                kda_geom,
                eff_parallel,
                qwen.dtypes,
                full_ctx,
                include_mixer=include_lm_head,
            ),
        ]
        if include_lm_head:
            tail_parts.append(
                _compute_lm_head_cost(kda_geom, eff_parallel, qwen.dtypes, full_ctx)
            )
        else:
            p2p_coll = make(
                "pp_p2p",
                "p2p",
                float(rows * kda_geom.hidden * kda_geom.hc_mult)
                * ACTIVATION_BYTES_BF16,
                eff_parallel.pp,
                CollectiveConfig(
                    algo=eff_parallel.ar_algo,
                    ranks_per_chip=eff_parallel.ranks_per_chip or chip.cores_per_chip,
                ),
            )
            tail_parts.append(
                ModuleCost(
                    name="pp_p2p",
                    hbm_bytes=0.0,
                    fp8_flops=0.0,
                    bf16_flops=0.0,
                    collectives=(p2p_coll,),
                    unique_collectives=((p2p_coll, 1),),
                    vector_flops=0.0,
                    strict_vector_flops=0.0,
                )
            )
        direct_tail = tuple(mod for mod in tail_parts if mod is not None)
        tail_key = (pp_scale, rows, decode_rows, batch, chip, include_lm_head)
        cached_tail = _tail_non_attn_cached(
            kda_geom, eff_parallel, qwen.dtypes, tail_key
        )
        expected_names = (
            ["ple", "hc_proj", "lm_head"]
            if include_lm_head
            else ["ple", "hc_proj", "pp_p2p"]
        )
        assert [mod.name for mod in cached_tail] == expected_names
        assert cached_tail == direct_tail


def test_unpacked_sub_byte_weights_skip_subchannel_partial_sum_scaling() -> None:
    """Verify unpacked FP4 skips block scaling while FP8 dense and native FP4 scale."""
    base_geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    geom_blk1 = dc_replace(base_geometry, weight_block_size=(1, 1))
    geom_blk32 = dc_replace(base_geometry, weight_block_size=(1, 32))
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=1024)
    tpu_chip = CHIPS["tpu7x"]
    native_fp4_chip = dc_replace(tpu_chip, fp4_flops=tpu_chip.fp8_flops)

    fp8_dtypes = Dtypes(
        w_dense=FP8_BYTES,
        w_dense_dtype="fp8",
        w_expert=FP8_BYTES,
        w_expert_dtype="fp8",
    )
    gqa_fp8_blk1 = {
        m.name: m
        for m in pass_costs(geom_blk1, parallel, shape, fp8_dtypes, chip=tpu_chip)
    }["gqa"]
    gqa_fp8_blk32 = {
        m.name: m
        for m in pass_costs(geom_blk32, parallel, shape, fp8_dtypes, chip=tpu_chip)
    }["gqa"]
    assert gqa_fp8_blk32.vector_flops > gqa_fp8_blk1.vector_flops

    nvfp4_dtypes = Dtypes(
        w_dense=BF16_BYTES,
        w_dense_dtype="bfloat16",
        w_expert=FP4_BYTES,
        w_expert_dtype="nvfp4",
    )
    moe_shape = StepShape(batch=1, rows_per_seq=1, context=0)
    moe_tpu_blk1 = {
        m.name: m
        for m in pass_costs(geom_blk1, parallel, moe_shape, nvfp4_dtypes, chip=tpu_chip)
    }["moe"]
    moe_tpu_blk32 = {
        m.name: m
        for m in pass_costs(
            geom_blk32, parallel, moe_shape, nvfp4_dtypes, chip=tpu_chip
        )
    }["moe"]
    assert moe_tpu_blk32.vector_flops == pytest.approx(moe_tpu_blk1.vector_flops)
    assert moe_tpu_blk32.strict_vector_flops == pytest.approx(
        moe_tpu_blk1.strict_vector_flops
    )

    moe_native_blk1 = {
        m.name: m
        for m in pass_costs(
            geom_blk1, parallel, moe_shape, nvfp4_dtypes, chip=native_fp4_chip
        )
    }["moe"]
    moe_native_blk32 = {
        m.name: m
        for m in pass_costs(
            geom_blk32, parallel, moe_shape, nvfp4_dtypes, chip=native_fp4_chip
        )
    }["moe"]
    assert moe_native_blk32.vector_flops > moe_native_blk1.vector_flops


def test_pass_costs_include_flags_preserve_pp_p2p_when_pp_gt_1() -> None:
    """Verify include_lm_head=False keeps pp_p2p at pp>1 and omits lm_head/embed."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    shape = StepShape(batch=4, rows_per_seq=1, context=128)
    par_pp2 = Parallel(tp=4, pp=2, ep=4, moe="ep")
    with_lm = modules_by_name(bundle.geometry, par_pp2, shape, bundle.dtypes, chip=chip)
    no_lm = modules_by_name(
        bundle.geometry,
        par_pp2,
        shape,
        bundle.dtypes,
        chip=chip,
        include_lm_head=False,
    )
    assert "lm_head" not in no_lm
    assert "pp_p2p" in no_lm
    assert no_lm["pp_p2p"].hbm_bytes == 0.0
    assert no_lm["pp_p2p"].fp8_flops == 0.0
    assert no_lm["pp_p2p"].bf16_flops == 0.0
    lm_p2p = next(c for c in with_lm["lm_head"].collectives if c.name == "pp_p2p")
    assert no_lm["pp_p2p"].collectives == (lm_p2p,)

    no_lm_pp1 = modules_by_name(
        bundle.geometry,
        Parallel(tp=8, pp=1, ep=8, moe="ep"),
        shape,
        bundle.dtypes,
        chip=chip,
        include_lm_head=False,
        include_embed=False,
    )
    assert "lm_head" not in no_lm_pp1
    assert "pp_p2p" not in no_lm_pp1
    assert "embed" not in no_lm_pp1
