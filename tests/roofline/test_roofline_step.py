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
"""Unit tests for step floors, speculative cycles, and multihost chains."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    hybrid_layer_config,
    load_locked_bundle,
    load_locked_config,
    modules_by_name,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    ChipSpec,
    Dtypes,
    FloorOptions,
    ModelGeometry,
    Parallel,
    SeqKvLayout,
    ServingRequest,
    SpecShape,
    StepShape,
    UnpaddedFloorOptions,
    cli,
    from_hf_config,
    hbm_footprint_per_core_bytes,
    pass_costs,
    plan,
    spec_cycle_floor,
    step_floor,
    torus_collective_s,
    unpadded_strict_resource_buckets,
)
from vllm_torchtpu.roofline import constants as rf_constants
from vllm_torchtpu.roofline import memory as rf_memory
from vllm_torchtpu.roofline.collectives import (
    CollectiveConfig,
    CutPlacementOptions,
    make,
    min_collective_cut_bound_s,
    outer_submesh_for_group,
    submesh_for_group,
)
from vllm_torchtpu.roofline.geometry import _from_hf_config_dry_run
from vllm_torchtpu.roofline.memory import compute_w_attn, compute_w_ffn
from vllm_torchtpu.roofline.modules import (
    ModuleCost,
    _dsa_indexer_layer_weight_elems_strict,
    dsa_indexer_layer_weight_elems,
    experts_touched,
    kv_bytes_per_token_per_layer,
    routed_moe_min_unpack_vector_flops,
)
from vllm_torchtpu.roofline.occupancy import ep_busiest_experts
from vllm_torchtpu.roofline.partition import balanced_pp_partition
from vllm_torchtpu.roofline.step import combine_modules

DOC_DTYPES = Dtypes(kv=2.0, w_aux=1.0)
EXAMPLE_FP8_DTYPES = Dtypes()
EXAMPLE_ACCEPT_LEN = 3.0
EXAMPLE_COLLECTIVE_LATENCY_S = 1e-05
WIDE_GEOM = ModelGeometry(
    hidden=8192,
    num_layers=4,
    layer_types=("linear_attention",) * 3 + ("full_attention",),
    num_heads=64,
    num_kv_heads=4,
    head_dim=256,
    attn_output_gate=True,
    linear_k_heads=16,
    linear_v_heads=64,
    linear_k_dim=128,
    linear_v_dim=128,
    conv_kernel=4,
    num_experts=512,
    top_k=10,
    moe_inter=1024,
    shared_inter=1024,
    vocab=248320,
    mtp_layers=0,
)


def test_hard_floor_is_max_of_resources() -> None:
    """Verify hard step floor selects maximum of resource, latency, and chain bounds."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    floor_result = step_floor(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=8),
        StepShape(batch=1, rows_per_seq=1, context=90036),
        FloorOptions(dtypes=DOC_DTYPES),
    )
    assert floor_result.hard_floor_s == pytest.approx(
        floor_result.resource_bound_s, rel=1e-12
    )
    assert floor_result.binding == "hbm"
    assert floor_result.hbm_s == pytest.approx(3859025920 / 3700000000000.0, rel=1e-12)
    sf_unpad = step_floor(
        geometry,
        replace(CHIPS["tpu7x"], mxu_m_tile=1),
        Parallel(tp=8),
        StepShape(batch=1, rows_per_seq=1, context=90036),
        FloorOptions(dtypes=DOC_DTYPES),
    )
    assert sf_unpad.matmul_s == pytest.approx(6.91932419228308e-06, rel=1e-09)
    assert floor_result.matmul_s == pytest.approx(0.00021617862158358742, rel=1e-09)
    tiny_mm = ChipSpec("tiny_mm", 100, 1e18, 1000000.0, 1000000.0, 100)
    sf_mm = step_floor(
        geometry,
        tiny_mm,
        Parallel(tp=8),
        StepShape(batch=1, context=10),
        FloorOptions(dtypes=DOC_DTYPES),
    )
    assert sf_mm.binding == "matmul"


def test_spec_rows_and_tokens_per_step() -> None:
    """Verify speculative decode rows and tokens per step across concurrencies."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    rows = plan(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=8),
        DOC_DTYPES,
        ServingRequest(
            context=90036,
            concurrencies=[1, 4],
            spec_window=3,
            acceptance_length=EXAMPLE_ACCEPT_LEN,
        ),
    )
    assert [r.rows for r in rows] == [4, 16]
    assert rows[0].tpot_floor_ms == pytest.approx(
        rows[0].hard_floor_ms / EXAMPLE_ACCEPT_LEN, rel=1e-12
    )
    assert experts_touched(512, 10, 4) == pytest.approx(38.84330928325653, rel=1e-12)
    cyc = spec_cycle_floor(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=8),
        SpecShape(batch=1, context=90036, spec_k=3),
        FloorOptions(dtypes=DOC_DTYPES),
    )
    assert sum(m.hbm_bytes for m in cyc.modules) == pytest.approx(
        7741562248.75, abs=1.0
    )


def test_chain_term_binds_with_latency() -> None:
    """Verify chain term binding under non-zero collective latency."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    shape = StepShape(batch=1, rows_per_seq=4, context=0)
    sf0 = step_floor(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=8),
        shape,
        FloorOptions(dtypes=EXAMPLE_FP8_DTYPES),
    )
    assert sf0.chain_s == pytest.approx(0.00086420352, rel=1e-06)
    assert sf0.binding == "hbm"
    sf1 = step_floor(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=8),
        shape,
        FloorOptions(
            dtypes=EXAMPLE_FP8_DTYPES, collective_latency_s=EXAMPLE_COLLECTIVE_LATENCY_S
        ),
    )
    expected_hops = sum(
        c.hops for m in sf0.modules for c in m.collectives if c.group > 1
    )
    assert sf1.chain_s == pytest.approx(
        sf0.chain_s + expected_hops * EXAMPLE_COLLECTIVE_LATENCY_S, rel=1e-06
    )
    assert sf1.hard_floor_s == sf0.hard_floor_s
    assert sf1.serial_estimate_s == pytest.approx(
        sf0.serial_estimate_s + expected_hops * EXAMPLE_COLLECTIVE_LATENCY_S, rel=1e-06
    )


def test_hf_config_quantization_dtypes_and_10_families() -> None:
    """Verify quantization dtype extraction across 10 layer families."""
    dt_fp8 = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head", "mlp.gate", "mtp.fc"],
            },
        }
    )
    assert dt_fp8.w_dense == pytest.approx(1.0 + 4.0 / (128.0 * 128.0))
    assert dt_fp8.lm_head == pytest.approx(2.0)
    assert dt_fp8.w_aux == pytest.approx(2.0)
    fp8_mods = {
        m.name: m
        for m in pass_costs(
            from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json")),
            Parallel(tp=8),
            StepShape(
                batch=0, rows_per_seq=0, context=0, state_writes=0, prefill_tokens=2048
            ),
            dt_fp8,
        )
    }
    exact_1b_mods = {
        m.name: m
        for m in pass_costs(
            from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json")),
            Parallel(tp=8),
            StepShape(
                batch=0, rows_per_seq=0, context=0, state_writes=0, prefill_tokens=2048
            ),
            Dtypes(w_dense=1.0, w_expert=1.0, w_aux=2.0, act="a8"),
        )
    }
    min_fp8_flops = 800000000000.0
    assert fp8_mods["gqa"].fp8_flops == pytest.approx(exact_1b_mods["gqa"].fp8_flops)
    assert fp8_mods["gqa"].fp8_flops > min_fp8_flops
    dt_lin_ign = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["model.layers.0.linear_attn.in_proj_ba"],
            },
        }
    )
    assert dt_lin_ign.w_dense == pytest.approx(1.0 + 4.0 / (128.0 * 128.0))
    assert dt_lin_ign.lm_head == pytest.approx(2.0)
    assert dt_lin_ign.w_aux == pytest.approx(2.0)
    dt_lm_q = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "quantize_lm_head": True,
            },
        }
    )
    assert dt_lm_q.lm_head == pytest.approx(1.0 + 4.0 / (128.0 * 128.0))
    dt_modelopt = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        }
    )
    assert dt_modelopt.w_expert == pytest.approx(0.5625)
    dt_nvfp4 = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "nvfp4", "group_size": 16},
        }
    )
    assert dt_nvfp4.w_expert == pytest.approx(0.5625)
    dt_mxfp4 = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "mxfp4",
                "modules_to_not_convert": ["self_attn", "lm_head"],
            },
        }
    )
    assert dt_mxfp4.w_expert == pytest.approx(0.53125)
    assert dt_mxfp4.w_dense == pytest.approx(2.0)
    ten_family_cfg = {
        "model_type": "synthetic_ten_family",
        "hidden_size": 2048,
        "num_hidden_layers": 6,
        "layer_types": ["gqa", "mla", "dsa", "swa", "gdn", "kda"],
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "index_n_heads": 8,
        "index_head_dim": 64,
        "index_topk": 512,
        "sliding_window": 256,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "n_routed_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512,
        "intermediate_size": 4096,
        "first_k_dense_replace": 1,
        "num_nextn_predict_layers": 2,
        "per_layer_input_dim": 256,
        "vocab_size": 32000,
    }
    expected_mtp_layers = 2
    geometry = _from_hf_config_dry_run(ten_family_cfg)
    assert geometry.mtp_layers == expected_mtp_layers
    mods = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=4, moe="ep"),
            StepShape(batch=2, rows_per_seq=1, context=2048),
            Dtypes(),
        )
    }
    for expected in ("gqa", "mla", "dsa", "swa", "gdn", "kda", "mlp", "moe", "ple"):
        assert expected in mods
        assert mods[expected].hbm_bytes > 0.0
    cyc = spec_cycle_floor(
        geometry,
        CHIPS["tpu7x"],
        Parallel(tp=4, moe="ep"),
        SpecShape(batch=2, context=2048, spec_k=geometry.mtp_layers),
        FloorOptions(dtypes=EXAMPLE_FP8_DTYPES),
    )
    assert any(m.name == "draft_fc" for m in cyc.modules)
    with pytest.raises(ValueError, match="Unknown layer_type"):
        from_hf_config(
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 1024,
                "num_hidden_layers": 2,
                "layer_types": ["full_attention", "alien_block"],
                "num_attention_heads": 8,
                "vocab_size": 1000,
            }
        )


def test_pcp_dcp_mutual_exclusion_and_mixed_step() -> None:
    """Verify PCP+DCP coexistence shards prefill KV and mixed steps price cleanly."""
    pcp_dcp = Parallel(tp=8, kv_split=4, pcp=2)
    assert (pcp_dcp.pcp, pcp_dcp.kv_split) == (2, 4)
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    par_p1 = Parallel(tp=8, moe="ep", pcp=1)
    par_p4 = Parallel(tp=8, moe="ep", pcp=4)
    opts_fp8 = FloorOptions(dtypes=EXAMPLE_FP8_DTYPES)
    sf_miss = step_floor(
        geometry,
        chip,
        par_p1,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.0,
        ),
        opts_fp8,
    )
    sf_hit = step_floor(
        geometry,
        chip,
        par_p1,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.92,
        ),
        opts_fp8,
    )
    sf_pcp = step_floor(
        geometry,
        chip,
        par_p4,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.0,
        ),
        opts_fp8,
    )
    chip_unpad = replace(chip, mxu_m_tile=1)
    sf_miss_u = step_floor(
        geometry,
        chip_unpad,
        par_p1,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.0,
        ),
        opts_fp8,
    )
    sf_hit_u = step_floor(
        geometry,
        chip_unpad,
        par_p1,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.92,
        ),
        opts_fp8,
    )
    sf_pcp_u = step_floor(
        geometry,
        chip_unpad,
        par_p4,
        StepShape(
            batch=0,
            rows_per_seq=0,
            state_writes=0,
            prefill_tokens=8192,
            prefix_hit_rate=0.0,
        ),
        opts_fp8,
    )
    assert sf_hit_u.matmul_s < sf_miss_u.matmul_s * 0.2
    assert sf_pcp_u.matmul_s < sf_miss_u.matmul_s * 0.4
    assert sf_hit.matmul_s < sf_miss.matmul_s
    assert sf_pcp.matmul_s < sf_miss.matmul_s
    decode_step_floor = step_floor(
        geometry,
        chip,
        par_p1,
        StepShape(batch=16, rows_per_seq=1, context=8192),
        opts_fp8,
    )
    sf_mix = step_floor(
        geometry,
        chip,
        par_p1,
        StepShape(batch=16, rows_per_seq=1, context=8192, prefill_tokens=2048),
        opts_fp8,
    )
    assert sf_mix.serial_estimate_s > decode_step_floor.serial_estimate_s * 1.5


def test_slice_topology_wraparound_and_d2d_ar_floor() -> None:
    """Verify slice topology torus hop counts, wraparound, and D2D all-reduce floors."""
    assert set(TOPOLOGIES) == {"2x2x1", "2x2x2", "2x2x4", "2x4x4", "4x4x4"}
    assert not TOPOLOGIES["2x2x4"].has_torus_wraparound
    assert not TOPOLOGIES["2x4x4"].has_torus_wraparound
    assert TOPOLOGIES["4x4x4"].has_torus_wraparound
    chip = CHIPS["tpu7x"]
    t_d2d = torus_collective_s("ar", 32 * 1024, (2, 1, 1, 1), chip, TOPOLOGIES["2x2x1"])
    t_host = torus_collective_s(
        "ar", 32 * 1024, (2, 2, 2, 1), chip, TOPOLOGIES["2x2x1"]
    )
    t_strided = torus_collective_s(
        "ar", 32 * 1024, (2, 1, 1, 4), chip, TOPOLOGIES["2x2x4"]
    )
    assert 0.0 < t_d2d < t_host < t_strided
    open_z4 = torus_collective_s(
        "ar", 64 * 1024 * 1024, (2, 1, 1, 4), chip, TOPOLOGIES["2x2x4"]
    )
    wrap_z4 = torus_collective_s(
        "ar", 64 * 1024 * 1024, (2, 1, 1, 4), chip, TOPOLOGIES["4x4x4"]
    )
    assert wrap_z4 < open_z4
    par_ep128 = Parallel(
        tp=8, dp=16, moe="ep", ep=128, moe_dispatch="ag_ep", mesh_axes=(2, 4, 1, 1)
    )
    tp_group_size = 8
    sf_128 = step_floor(
        WIDE_GEOM,
        chip,
        par_ep128,
        StepShape(batch=4, context=1024),
        FloorOptions(dtypes=EXAMPLE_FP8_DTYPES, topology=TOPOLOGIES["4x4x4"]),
    )
    exp_chain_128 = sum(
        torus_collective_s(
            c.kind,
            c.payload,
            (2, 4, 1, 1) if c.group == tp_group_size else (2, 4, 4, 4),
            chip,
            TOPOLOGIES["4x4x4"],
        )
        for m in sf_128.modules
        for c in m.collectives
        if c.group > 1
    )
    assert exp_chain_128 > 0.0
    assert sf_128.chain_s == pytest.approx(exp_chain_128, rel=1e-06)
    assert submesh_for_group(128, TOPOLOGIES["4x4x4"], 2, (2, 4, 1, 1)) == (2, 4, 4, 4)
    with pytest.raises(ValueError, match="exceeds topology"):
        submesh_for_group(64, TOPOLOGIES["2x2x2"], 2)


def test_spec_cycle_verify_writes_state_once() -> None:
    """Verify speculative verify step performs state writes exactly once."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    parallel = Parallel(tp=8, kv_split=4, moe="ep")
    opts_doc = FloorOptions(dtypes=DOC_DTYPES)
    cyc = spec_cycle_floor(
        geometry,
        CHIPS["tpu7x"],
        parallel,
        SpecShape(batch=4, context=4096, spec_k=3),
        opts_doc,
    )
    ver_once = step_floor(
        geometry,
        CHIPS["tpu7x"],
        parallel,
        StepShape(batch=4, rows_per_seq=4, context=4096, state_writes=1),
        opts_doc,
    )
    ver_k1 = step_floor(
        geometry,
        CHIPS["tpu7x"],
        parallel,
        StepShape(batch=4, rows_per_seq=4, context=4096, state_writes=4),
        opts_doc,
    )
    gdn_cyc = next(m for m in cyc.modules if m.name == "gdn")
    gdn_once = next(m for m in ver_once.modules if m.name == "gdn")
    gdn_k1 = next(m for m in ver_k1.modules if m.name == "gdn")
    assert gdn_cyc.hbm_bytes == pytest.approx(gdn_once.hbm_bytes, abs=1e-06)
    assert gdn_cyc.hbm_bytes < gdn_k1.hbm_bytes


def test_assumed_hop_latency_is_reported_outside_the_bound() -> None:
    """Verify assumed hop latency is reported outside the hard resource bound."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    inf_chip = replace(
        CHIPS["tpu7x"],
        hbm_bw=1e30,
        fp8_flops=1e30,
        bf16_flops=1e30,
        vector_flops=1e30,
        ici_bw=1e30,
        ici_link_bw=1e30,
    )
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    floor_result = step_floor(
        geometry,
        inf_chip,
        parallel,
        shape,
        FloorOptions(topology=TOPOLOGIES["2x2x1"]),
    )
    assert floor_result.latency_assumed_s > 0.0
    assert floor_result.serial_estimate_s >= floor_result.latency_assumed_s
    assert floor_result.coll_bound_s < floor_result.latency_assumed_s
    assert floor_result.hard_floor_s < floor_result.latency_assumed_s


def test_mla_and_ple_missing_field_validations() -> None:
    """Verify MLA and PLE config field validations raise informative ValueError."""
    bad_mla_kv = ModelGeometry(
        hidden=4096,
        num_layers=2,
        layer_types=("mla", "mla"),
        num_heads=32,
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
        vocab=1000,
        mtp_layers=0,
        kv_lora_rank=0,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
    )
    with pytest.raises(ValueError, match="kv_lora_rank"):
        pass_costs(
            bad_mla_kv,
            Parallel(tp=1),
            StepShape(batch=1, rows_per_seq=1),
            EXAMPLE_FP8_DTYPES,
        )
    bad_ple = ModelGeometry(
        hidden=4096,
        num_layers=2,
        layer_types=("ple",),
        num_heads=32,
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
        vocab=1000,
        mtp_layers=0,
        ple_dim=0,
    )
    with pytest.raises(ValueError, match="ple_dim"):
        pass_costs(
            bad_ple,
            Parallel(tp=1),
            StepShape(batch=1, rows_per_seq=1),
            EXAMPLE_FP8_DTYPES,
        )


def test_hf_loader_dtype_validations() -> None:
    """Verify HF loader dtype and quantization config error validations."""
    expected_w_dense = 1.0
    expected_lm_head = 2.0
    expected_fp32_state = 4.0
    with pytest.raises(ValueError, match="dtype"):
        rf.dtypes_from_hf_config({"hidden_size": 4096})
    dt_q_default = rf.dtypes_from_hf_config(
        {"quantization_config": {"quant_method": "fp8"}}
    )
    assert dt_q_default.w_dense == expected_w_dense
    assert dt_q_default.lm_head == expected_lm_head
    assert dt_q_default.state == pytest.approx(expected_fp32_state)
    dt_awq = rf.dtypes_from_hf_config(
        {
            "dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "scale_dtype": "bfloat16",
            },
        }
    )
    assert dt_awq.act == "a16"
    assert dt_awq.state == pytest.approx(expected_fp32_state)
    with pytest.raises(ValueError, match="Unknown base dtype"):
        rf.dtypes_from_hf_config({"dtype": "unknown_type"})
    with pytest.raises(ValueError, match="group_size"):
        rf.dtypes_from_hf_config(
            {"dtype": "bfloat16", "quantization_config": {"bits": 4}}
        )
    with pytest.raises(ValueError, match="scale_bytes"):
        rf.dtypes_from_hf_config(
            {"dtype": "bfloat16", "quantization_config": {"bits": 4, "group_size": 32}}
        )


def test_serving_plan_dp_throughput_invariance_on_locked_fixtures() -> None:
    """Verify DP=1 and DP=2 achieve identical per-chip output throughput."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    chip = CHIPS["tpu7x"]
    for fixture_name, repo in (
        ("qwen3_5_397b_fp8.json", "Qwen/Qwen3.5-397B-A17B-FP8"),
        ("glm_5_2_fp8.json", "zai-org/GLM-5.2-FP8"),
    ):
        config = json.loads((fixtures_dir / fixture_name).read_text())
        geometry = from_hf_config(config, model_ref=repo)
        dtypes = rf.dtypes_from_hf_config(config)
        req = ServingRequest(context=4096, concurrencies=[4])
        row_dp1 = plan(
            geometry, chip, Parallel(tp=8, dp=1, moe="tp_slice"), dtypes, req
        )[0]
        row_dp2 = plan(
            geometry, chip, Parallel(tp=8, dp=2, moe="tp_slice"), dtypes, req
        )[0]
        assert row_dp1.hard_floor_ms == pytest.approx(row_dp2.hard_floor_ms, rel=1e-9)
        assert row_dp2.output_tput_ceil_per_chip == pytest.approx(
            row_dp1.output_tput_ceil_per_chip, rel=1e-9
        )


def test_lm_head_sampled_rows_and_pp_invariance() -> None:
    """Verify lm_head prices sampled rows only (including MTP) without PP division."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    dtypes = Dtypes(w_dense=1.0, w_expert=1.0, lm_head=2.0, act="a8")
    pre_short = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, pp=1),
            StepShape(batch=1, rows_per_seq=0, prefill_tokens=128),
            dtypes,
        )
    }["lm_head"]
    pre_long = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, pp=1),
            StepShape(batch=1, rows_per_seq=0, prefill_tokens=4096),
            dtypes,
        )
    }["lm_head"]
    assert pre_short.bf16_flops == pytest.approx(pre_long.bf16_flops, rel=1e-9)

    dec_k0 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, pp=1),
            StepShape(batch=4, rows_per_seq=1, context=1024),
            dtypes,
        )
    }["lm_head"]
    dec_k3 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, pp=1),
            StepShape(batch=4, rows_per_seq=4, context=1024),
            dtypes,
        )
    }["lm_head"]
    dec_pp4 = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8, pp=4),
            StepShape(batch=4, rows_per_seq=1, context=1024),
            dtypes,
        )
    }["lm_head"]
    assert dec_k3.bf16_flops == pytest.approx(4.0 * dec_k0.bf16_flops, rel=1e-9)
    assert dec_pp4.hbm_bytes == pytest.approx(dec_k0.hbm_bytes, rel=1e-9)


def test_dsa_indexer_replicated_index_share_and_scoring_flops() -> None:
    """Verify GLM-5.2 IndexShare scales indexer weights and charges scoring FLOPs."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    glm_cfg = json.loads((fixtures_dir / "glm_5_2_fp8.json").read_text())
    geometry = from_hf_config(glm_cfg, model_ref="zai-org/GLM-5.2-FP8")
    dtypes = rf.dtypes_from_hf_config(glm_cfg)
    short_dsa = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8),
            StepShape(batch=2, rows_per_seq=1, context=1024),
            dtypes,
        )
    }["dsa"]
    long_dsa = {
        m.name: m
        for m in pass_costs(
            geometry,
            Parallel(tp=8),
            StepShape(batch=2, rows_per_seq=1, context=8192),
            dtypes,
        )
    }["dsa"]
    assert long_dsa.fp8_flops > short_dsa.fp8_flops
    assert long_dsa.strict_fp8_flops > short_dsa.strict_fp8_flops

    all_full_cfg = {**glm_cfg, "indexer_types": ["full"] * 78}
    all_full_geom = from_hf_config(all_full_cfg)
    all_full_dsa = {
        m.name: m
        for m in pass_costs(
            all_full_geom,
            Parallel(tp=8),
            StepShape(batch=2, rows_per_seq=1, context=8192),
            dtypes,
        )
    }["dsa"]
    assert all_full_dsa.hbm_bytes > long_dsa.hbm_bytes

    # Check replicated indexer weight bytes vs. TP-sharded strict bytes at context=0.
    idx_full_layers = geometry.indexer_types.count("full")
    assert idx_full_layers > 0
    for tp in (4, 8):
        dsa_zero_ctx = {
            m.name: m
            for m in pass_costs(
                geometry,
                Parallel(tp=tp),
                StepShape(batch=1, rows_per_seq=1, context=0),
                dtypes,
            )
        }["dsa"]
        expected_delta = (
            idx_full_layers
            * (
                dsa_indexer_layer_weight_elems(geometry)
                - _dsa_indexer_layer_weight_elems_strict(geometry, tp)
            )
            * dtypes.w_dense
        )
        assert expected_delta > 0.0
        assert (
            dsa_zero_ctx.hbm_bytes - dsa_zero_ctx.strict_hbm_bytes
        ) == pytest.approx(expected_delta, rel=1e-9)


def test_locked_fixture_quantization_and_hc_lowrank() -> None:
    """Verify ModelOpt NVFP4, FP8, and hyper-connection low-rank costs."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    for nvfp4_file in ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json"):
        config = json.loads((fixtures_dir / nvfp4_file).read_text())
        dtypes = rf.dtypes_from_hf_config(config)
        assert dtypes.act == "a4"
        assert dtypes.w_dense == pytest.approx(2.0)
        assert dtypes.w_expert == pytest.approx(0.5625)
        assert dtypes.w_aux == pytest.approx(2.0)

    dt_modelopt_fp8 = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"},
        }
    )
    assert dt_modelopt_fp8.w_expert == pytest.approx(1.0)
    assert dt_modelopt_fp8.w_dense == pytest.approx(1.0)

    hc_geom = replace(
        from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json")),
        hc_mult=4,
        hc_lowrank=64,
    )
    hc_mods = {
        m.name: m
        for m in pass_costs(
            hc_geom,
            Parallel(tp=8),
            StepShape(batch=2, rows_per_seq=1, context=1024),
            Dtypes(w_dense=2.0, w_expert=1.0),
        )
    }
    assert "ple" not in hc_mods
    assert "hc_proj" in hc_mods
    assert hc_mods["hc_proj"].hbm_bytes > 0.0


def test_topology_none_uses_torus_collective_schedule() -> None:
    """Verify topology=None prices collectives via torus_collective_s."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=4, context=0)
    sf_none = step_floor(
        geometry, chip, parallel, shape, FloorOptions(dtypes=EXAMPLE_FP8_DTYPES)
    )
    expected_chain_s = sum(
        torus_collective_s(
            c.kind,
            c.payload,
            submesh_for_group(
                c.group, None, parallel.ranks_per_chip, parallel.mesh_axes
            ),
            chip,
            None,
        )
        for m in sf_none.modules
        for c in m.collectives
        if c.group > 1
    )
    assert sf_none.chain_s == pytest.approx(expected_chain_s, rel=1e-09)


def test_coll_bound_is_the_cut_bound_sum() -> None:
    """Verify coll_bound_s is the cut bound sum and ignores hop latency."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    opts = FloorOptions(
        dtypes=EXAMPLE_FP8_DTYPES,
        topology=TOPOLOGIES["2x2x1"],
        collective_latency_s=50e-6,
    )
    floor_result = step_floor(geometry, chip, parallel, shape, opts)
    sf_zero_hop = step_floor(
        geometry, replace(chip, ici_hop_latency_s=0.0), parallel, shape, opts
    )
    assert floor_result.coll_bound_s > 0.0
    assert floor_result.hard_floor_s >= floor_result.coll_bound_s - 1e-12
    assert floor_result.coll_bound_s == pytest.approx(
        sf_zero_hop.coll_bound_s, rel=1e-12
    )


def test_hard_floor_ignores_assumed_hop_latency() -> None:
    """Verify hard_floor_s and coll_bound_s ignore assumed hop latency."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    opts = FloorOptions(topology=TOPOLOGIES["2x2x1"])
    sf_default = step_floor(geometry, chip, parallel, shape, opts)
    slow_chip = replace(chip, ici_hop_latency_s=1.0)
    sf_slow = step_floor(geometry, slow_chip, parallel, shape, opts)
    assert sf_slow.hard_floor_s == pytest.approx(sf_default.hard_floor_s, rel=1e-12)
    assert sf_slow.coll_bound_s == pytest.approx(sf_default.coll_bound_s, rel=1e-12)
    assert sf_slow.serial_estimate_s > sf_default.serial_estimate_s


def test_vector_bound_uses_fast_bracket_end_and_bounds_estimate() -> None:
    """Verify strict vector_bound_s <= vector_s across the entire public bracket."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    opts = FloorOptions(dtypes=Dtypes(w_expert=0.5))
    sf_default = step_floor(geometry, chip, parallel, shape, opts)
    fast_ratio = rf_constants.VECTOR_TO_BF16_RATIO_BRACKET[1]
    fast_chip = replace(
        chip,
        vector_flops=chip.bf16_flops * fast_ratio,
        vector_flops_overridden=True,
    )
    sf_fast = step_floor(geometry, fast_chip, parallel, shape, opts)
    assert sf_default.vector_bound_s == pytest.approx(sf_fast.vector_bound_s)
    for ratio in (
        rf_constants.VECTOR_TO_BF16_RATIO_BRACKET[0],
        rf_constants.DEFAULT_VECTOR_TO_BF16_RATIO,
        rf_constants.VECTOR_TO_BF16_RATIO_BRACKET[1],
    ):
        probe_chip = replace(chip, vector_flops=chip.bf16_flops * ratio)
        sf_probe = step_floor(geometry, probe_chip, parallel, shape, opts)
        assert sf_default.vector_bound_s <= sf_probe.vector_s


def test_strict_counts_ignore_kernel_row_tile() -> None:
    """Verify strict matmul, vector, HBM and hard floors ignore mxu_m_tile."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    parallel = Parallel(tp=8)
    shape = StepShape(batch=1, rows_per_seq=1, context=0)
    chips_by_tile = {
        tile: replace(CHIPS["tpu7x"], mxu_m_tile=tile) for tile in (1, 256, 512)
    }

    floors_moe = {
        tile: step_floor(geometry, chip, parallel, shape)
        for tile, chip in chips_by_tile.items()
    }
    for field_name in (
        "matmul_bound_s",
        "vector_bound_s",
        "hbm_bound_s",
        "hard_floor_s",
    ):
        values = [getattr(floors_moe[tile], field_name) for tile in (1, 256, 512)]
        assert values[0] == pytest.approx(values[1], rel=1e-12)
        assert values[1] == pytest.approx(values[2], rel=1e-12)

    llama_config = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "intermediate_size": 11008,
        "vocab_size": 32000,
    }
    dense_geometry = from_hf_config(llama_config)
    floors_dense = {
        tile: step_floor(dense_geometry, chip, parallel, shape)
        for tile, chip in chips_by_tile.items()
    }
    for field_name in (
        "matmul_bound_s",
        "vector_bound_s",
        "hbm_bound_s",
        "hard_floor_s",
    ):
        values = [getattr(floors_dense[tile], field_name) for tile in (1, 256, 512)]
        assert values[0] == pytest.approx(values[1], rel=1e-12)
        assert values[1] == pytest.approx(values[2], rel=1e-12)


def test_serving_plan_bounds_ep_chips_and_auto_topology() -> None:
    """Verify serving.plan validates spec bounds, EP chip count, and auto topology."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_nvfp4.json"))
    chip = CHIPS["tpu7x"]
    dtypes = Dtypes()
    bad_spec_window = -1
    with pytest.raises(ValueError, match="spec_window"):
        plan(
            geometry,
            chip,
            Parallel(tp=8),
            dtypes,
            ServingRequest(
                context=512, concurrencies=(1,), spec_window=bad_spec_window
            ),
        )
    with pytest.raises(ValueError, match="acceptance_length"):
        plan(
            geometry,
            chip,
            Parallel(tp=8),
            dtypes,
            ServingRequest(
                context=512, concurrencies=(1,), spec_window=0, acceptance_length=2.0
            ),
        )
    spec_win = 3
    with pytest.raises(ValueError, match="acceptance_length"):
        plan(
            geometry,
            chip,
            Parallel(tp=8),
            dtypes,
            ServingRequest(
                context=512,
                concurrencies=(1,),
                spec_window=spec_win,
                acceptance_length=None,
            ),
        )
    below_min_al = 0.5
    above_max_al = float(spec_win + 2)
    for bad_al in (below_min_al, above_max_al):
        with pytest.raises(ValueError, match="acceptance_length"):
            plan(
                geometry,
                chip,
                Parallel(tp=8),
                dtypes,
                ServingRequest(
                    context=512,
                    concurrencies=(1,),
                    spec_window=spec_win,
                    acceptance_length=bad_al,
                ),
            )

    # Standalone EP=8 with TP=1 spans 8 ranks (4 chips on 2-core chips), not 1 rank.
    concurrency = 8
    ctx = 256
    ep_ranks = 8
    ranks_per_chip = rf_constants.DEFAULT_CORES_PER_CHIP
    ep_chips = float(ep_ranks) / float(ranks_per_chip)
    ep_only = Parallel(tp=1, ep=ep_ranks, moe="ep", dp=1, ranks_per_chip=ranks_per_chip)
    rows = plan(
        geometry,
        chip,
        ep_only,
        dtypes,
        ServingRequest(
            context=ctx, concurrencies=(concurrency,), collective_latency_us=1.0
        ),
    )
    sf_explicit = step_floor(
        geometry,
        chip,
        ep_only,
        StepShape(batch=concurrency, rows_per_seq=1, context=ctx),
        FloorOptions(
            dtypes=dtypes,
            collective_latency_s=rf_constants.UNIT_MICRO,
            topology=TOPOLOGIES["2x2x1"],
        ),
    )
    tol = 1e-9
    expected_tput = float(concurrency) / sf_explicit.hard_floor_s / ep_chips
    assert rows[0].hard_floor_ms == pytest.approx(
        sf_explicit.hard_floor_s * rf_constants.UNIT_MILLIS_PER_SECOND, rel=tol
    )
    assert rows[0].output_tput_ceil_per_chip == pytest.approx(expected_tput, rel=tol)


def test_spec_cycle_floor_preserves_structural_fields_and_intra_chip_zero_latency() -> (
    None
):
    """Verify draft structural fields hold and intra-chip hops add zero latency."""
    base_geom = ModelGeometry(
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
        num_experts=16,
        top_k=2,
        moe_inter=512,
        shared_inter=0,
        dense_inter=0,
        first_k_dense_replace=0,
        vocab=32000,
        mtp_layers=1,
        mtp_inter=0,
        routed_expert_hidden=256,
        hc_mult=1,
        global_head_dim=256,
        ple_dim=64,
        compress_ratios=(0.5,),
    )
    hc_geom = replace(base_geom, hc_mult=3)
    chip = CHIPS["tpu7x"]
    batch_n = 2
    ctx_n = 256
    spec_k = 2
    spec = SpecShape(batch=batch_n, context=ctx_n, spec_k=spec_k)

    # TP=2 fits inside 1 chip (ranks_per_chip=2) so ICI hops == 0 and latency == 0.
    intra_chip = Parallel(tp=2, ranks_per_chip=2)
    lat_s = rf_constants.UNIT_MICRO
    sf_base = spec_cycle_floor(
        base_geom,
        chip,
        intra_chip,
        spec,
        FloorOptions(collective_latency_s=lat_s, topology=TOPOLOGIES["2x2x1"]),
    )
    sf_hc = spec_cycle_floor(
        hc_geom,
        chip,
        intra_chip,
        spec,
        FloorOptions(collective_latency_s=lat_s, topology=TOPOLOGIES["2x2x1"]),
    )
    assert sf_base.latency_assumed_s == 0.0
    assert sf_hc.vector_s > sf_base.vector_s

    # Verify draft_moe runs cleanly and multi-chip tp adds hop latency.
    inter_chip = Parallel(tp=8, ranks_per_chip=2)
    sf_multi = spec_cycle_floor(
        hc_geom,
        chip,
        inter_chip,
        spec,
        FloorOptions(collective_latency_s=lat_s, topology=TOPOLOGIES["2x2x1"]),
    )
    draft_moe_mods = [m for m in sf_multi.modules if m.name == "draft_moe"]
    assert len(draft_moe_mods) == 1
    assert sf_multi.latency_assumed_s > 0.0


def test_hf_loader_heterogeneous_groups_block_scale_and_kv_guards() -> None:
    """Verify mixed config_groups, FP4 group_size, block scale_dtype, and KV guards."""
    block_sz = 128
    group_sz = 128
    eight_bits = 8
    four_bits = 4
    tol = 1e-12

    # Mixed config_groups: Linear in FP8 with block scale_dtype, MoE in 4-bit grouped.
    mixed_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "weight_block_size": [block_sz, block_sz],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "format": "float-quantized",
                    "weights": {
                        "num_bits": eight_bits,
                        "type": "float",
                        "scale_dtype": "float8_e4m3fn",
                    },
                    "input_activations": {"num_bits": eight_bits, "type": "float"},
                },
                "group_1": {
                    "targets": ["MoE"],
                    "weights": {
                        "num_bits": four_bits,
                        "group_size": group_sz,
                        "scale_dtype": "bfloat16",
                    },
                },
            },
        },
    }
    mixed_dt = rf.dtypes_from_hf_config(mixed_cfg)
    expected_fp8_e4m3_block = rf_constants.FP8_BYTES + (
        rf_constants.FP8_BYTES / float(block_sz * block_sz)
    )
    expected_int4_bf16_scale = 0.5 + rf_constants.BF16_BYTES / float(group_sz)
    assert mixed_dt.w_dense == pytest.approx(expected_fp8_e4m3_block, rel=tol)
    assert mixed_dt.w_expert == pytest.approx(expected_int4_bf16_scale, rel=tol)
    assert mixed_dt.w_dense_dtype == "fp8_block"
    assert mixed_dt.w_expert_dtype == "compressed-tensors_int4_packed"

    # compressed-tensors FP8 resolves w_expert_dtype to "fp8", not int4.
    ct_fp8_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "format": "fp8-quantized",
                    "weights": {"num_bits": eight_bits, "type": "float"},
                    "input_activations": {"num_bits": eight_bits, "type": "float"},
                }
            },
        },
    }
    ct_fp8_dt = rf.dtypes_from_hf_config(ct_fp8_cfg)
    assert ct_fp8_dt.w_dense_dtype == "fp8"
    assert ct_fp8_dt.w_expert_dtype == "fp8"
    assert ct_fp8_dt.w_expert == pytest.approx(rf_constants.FP8_BYTES, rel=tol)

    # NVFP4 / MXFP4 configs succeed without a group_size field.
    for fp4_method in ("nvfp4", "mxfp4"):
        fp4_cfg: dict[str, object] = {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": fp4_method,
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {"num_bits": four_bits},
                    }
                },
            },
        }
        fp4_dt = rf.dtypes_from_hf_config(fp4_cfg)
        assert fp4_dt.w_expert_dtype == fp4_method

    # Mapping kv_cache_scheme parses FP8 and 4-bit/FP4 KV cleanly.
    kv_map_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "kv_cache_scheme": {"type": "fp8", "num_bits": eight_bits},
        },
    }
    kv_map_dt = rf.dtypes_from_hf_config(kv_map_cfg)
    assert kv_map_dt.kv == pytest.approx(rf_constants.FP8_BYTES, rel=tol)
    assert kv_map_dt.kv_dtype == "fp8"

    for fp4_kv in ("fp4", "nvfp4", {"type": "nvfp4", "num_bits": four_bits}):
        dt_fp4_kv = rf.dtypes_from_hf_config(
            {
                "torch_dtype": "bfloat16",
                "quantization_config": {
                    "quant_method": "fp8",
                    "kv_cache_scheme": fp4_kv,
                },
            }
        )
        assert dt_fp4_kv.kv == pytest.approx(rf_constants.FP4_BYTES, rel=tol)
        assert dt_fp4_kv.kv_dtype == "fp4"


def test_compressed_tensors_int_quantized_w8a8_resolves_int8() -> None:
    """Verify compressed-tensors 8-bit int weights resolve to int8, not fp8."""
    cases = (
        ("int-quantized", "int", True, "int8", "int8", "a8"),
        ("int-quantized", "int", False, "int8", "int8", "a16"),
        ("float-quantized", "float", True, "fp8", "fp8", "a8"),
    )
    for fmt, w_type, has_act8, exp_dense, exp_expert, exp_act in cases:
        grp: dict[str, object] = {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": w_type},
        }
        if has_act8:
            grp["input_activations"] = {"num_bits": 8, "type": w_type}
        cfg: dict[str, object] = {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": fmt,
                "config_groups": {"group_0": grp},
            },
        }
        dt = rf.dtypes_from_hf_config(cfg)
        assert dt.w_dense_dtype == exp_dense
        assert dt.w_expert_dtype == exp_expert
        assert dt.act == exp_act
        assert dt.w_dense == pytest.approx(rf_constants.INT8_BYTES)
        assert dt.w_expert == pytest.approx(rf_constants.INT8_BYTES)

    mixed_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "int"},
                    "input_activations": {"num_bits": 8, "type": "int"},
                },
                "group_1": {
                    "targets": ["MoE"],
                    "weights": {"num_bits": 8, "type": "float"},
                    "input_activations": {"num_bits": 8, "type": "float"},
                },
            },
        },
    }
    mixed_dt = rf.dtypes_from_hf_config(mixed_cfg)
    assert mixed_dt.w_dense_dtype == "int8"
    assert mixed_dt.w_expert_dtype == "fp8"

    int16_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 16, "type": "int"},
                },
            },
        },
    }
    int16_dt = rf.dtypes_from_hf_config(int16_cfg)
    assert int16_dt.w_dense_dtype != "int8"
    assert int16_dt.w_expert_dtype != "int8"
    assert int16_dt.w_dense == pytest.approx(rf_constants.BF16_BYTES)
    assert int16_dt.w_expert == pytest.approx(rf_constants.BF16_BYTES)


def test_compressed_tensors_int_quantized_block_size_and_invalid_bits() -> None:
    """Verify int8 block-size pricing, fp8 precedence, and invalid group num_bits."""
    block_size = [128, 128]
    fp8_b = rf_constants.FP8_BYTES
    int8_b = rf_constants.INT8_BYTES
    for lin_type, moe_type in (("int", "int"), ("int", "float"), ("float", "int")):
        cfg: dict[str, object] = {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "int-quantized",
                "weight_block_size": block_size,
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {"num_bits": 8, "type": lin_type},
                    },
                    "group_1": {
                        "targets": ["MoE"],
                        "weights": {"num_bits": 8, "type": moe_type},
                    },
                },
            },
        }
        dt = rf.dtypes_from_hf_config(cfg)
        if lin_type == "int":
            assert dt.w_dense == pytest.approx(int8_b)
            assert dt.w_dense_dtype == "int8"
        else:
            assert dt.w_dense > fp8_b
            assert dt.w_dense_dtype == "fp8_block"
        if moe_type == "int":
            assert dt.w_expert == pytest.approx(int8_b)
            assert dt.w_expert_dtype == "int8"
        else:
            assert dt.w_expert > fp8_b
            assert dt.w_expert_dtype == "fp8_block"

    fp8_plain = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {"num_bits": 8, "type": "int"},
                    }
                },
            },
        }
    )
    assert fp8_plain.w_dense_dtype == "fp8"
    assert fp8_plain.w_expert_dtype == "fp8"
    fp8_block = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": block_size,
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {"num_bits": 8, "type": "int"},
                    }
                },
            },
        }
    )
    assert fp8_block.w_dense_dtype == "fp8_block"
    assert fp8_block.w_expert_dtype == "fp8_block"
    assert fp8_block.w_dense > fp8_b
    assert fp8_block.w_expert > fp8_b

    bad_qcfgs: list[dict[str, object]] = []
    for bad_bits in (2, 3, 32):
        bad_qcfgs.append(
            {
                "quant_method": "compressed-tensors",
                "kv_cache_scheme": "fp8",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": bad_bits,
                            "type": "int",
                            "group_size": 128,
                        },
                    }
                },
            }
        )
        bad_qcfgs.append(
            {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": bad_bits,
                            "type": "int",
                            "group_size": 128,
                        },
                    },
                    "group_1": {
                        "targets": ["MoE"],
                        "weights": {"num_bits": 8, "type": "int"},
                    },
                },
            }
        )
    for bad_qcfg in bad_qcfgs:
        with pytest.raises(ValueError, match="num_bits"):
            rf.dtypes_from_hf_config(
                {"torch_dtype": "bfloat16", "quantization_config": bad_qcfg}
            )
        audit_cfg = load_locked_config("glm_5_2_fp8.json")
        audit_cfg["quantization_config"] = bad_qcfg
        audit = rf.audit_hf_config(audit_cfg)
        assert audit.onboarding_tier == "tier1_config_needed"
        assert audit.geometry is None
        assert any("num_bits" in reason for reason in audit.blocking_reasons)


@pytest.mark.parametrize("fmt", ["int-quantized", "fp8-quantized"])
def test_input_activations_unsupported_num_bits_fail_closed(fmt: str) -> None:
    """Verify unsupported input_activations.num_bits fail closed like weights."""
    w_type = "int" if fmt == "int-quantized" else "float"
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    for bad_bits in (2, 3, 32):
        bad_qcfg: dict[str, object] = {
            "quant_method": "compressed-tensors",
            "format": fmt,
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": w_type},
                    "input_activations": {"num_bits": bad_bits, "type": w_type},
                }
            },
        }
        with pytest.raises(ValueError, match="num_bits"):
            rf.dtypes_from_hf_config(
                {"torch_dtype": "bfloat16", "quantization_config": bad_qcfg}
            )
        audit = rf.audit_hf_config({**base_cfg, "quantization_config": bad_qcfg})
        assert audit.onboarding_tier == "tier1_config_needed"
        assert audit.geometry is None
        assert any("num_bits" in reason for reason in audit.blocking_reasons)

    for act_bits, expected_mode in ((4, "a4"), (8, "a8"), (16, "a16")):
        good_qcfg: dict[str, object] = {
            "quant_method": "compressed-tensors",
            "format": fmt,
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": w_type},
                    "input_activations": {"num_bits": act_bits, "type": w_type},
                }
            },
        }
        parsed = rf.dtypes_from_hf_config(
            {"torch_dtype": "bfloat16", "quantization_config": good_qcfg}
        )
        assert parsed.act == expected_mode


@pytest.mark.parametrize(
    "kv_key",
    ["kv_cache_scheme", "kv_cache_dtype", "kv_cache_quant_algo"],
)
def test_unpriced_weight_quant_with_kv_scheme_fails_closed(kv_key: str) -> None:
    """Verify explicit KV scheme does not bypass unpriced weight-quant checks."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    unpriced_decls: tuple[dict[str, object], ...] = (
        {"quant_method": "awq"},
        {"quant_method": "gptq"},
        {"quant_method": "bitsandbytes"},
        {"quant_method": "modelopt"},
        {"quant_method": "compressed-tensors"},
        {"format": "int-quantized"},
        {"config_groups": {"g0": {"targets": ["Linear"]}}},
        {"weight_only": True},
    )
    for decl in unpriced_decls:
        bad_qcfg: dict[str, object] = {**decl, kv_key: "fp8"}
        with pytest.raises(ValueError, match="quantization_config"):
            rf.dtypes_from_hf_config(
                {"torch_dtype": "bfloat16", "quantization_config": bad_qcfg}
            )
        audit = rf.audit_hf_config({**base_cfg, "quantization_config": bad_qcfg})
        assert audit.onboarding_tier == "tier1_config_needed"
        assert audit.geometry is None

    kv_only = rf.dtypes_from_hf_config(
        {"torch_dtype": "bfloat16", "quantization_config": {kv_key: "fp8"}},
        serving_bound=False,
    )
    assert kv_only.kv == pytest.approx(rf_constants.FP8_BYTES)
    assert kv_only.w_dense == pytest.approx(rf_constants.BF16_BYTES)
    assert kv_only.w_expert == pytest.approx(rf_constants.BF16_BYTES)

    priced_awq = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "scale_dtype": "bfloat16",
                kv_key: "fp8",
            },
        },
        serving_bound=False,
    )
    assert priced_awq.kv == pytest.approx(rf_constants.FP8_BYTES)
    assert priced_awq.act == "a16"
    assert priced_awq.w_dense < rf_constants.FP8_BYTES


def _assert_mixed_group_rejected(
    base_cfg: dict[str, object],
    qcfg: dict[str, object],
    bad_group: str,
) -> None:
    """Assert mixed config_groups qcfg fails closed on both loader and audit."""
    pattern = rf"config_groups\.{bad_group}"
    with pytest.raises(ValueError, match=pattern):
        rf.dtypes_from_hf_config(
            {"torch_dtype": "bfloat16", "quantization_config": qcfg}
        )
    audit = rf.audit_hf_config({**base_cfg, "quantization_config": qcfg})
    assert audit.onboarding_tier == "tier1_config_needed"
    assert audit.geometry is None
    assert any(
        f"config_groups.{bad_group}" in reason for reason in audit.blocking_reasons
    )


def test_mixed_config_groups_unpriced_role_fails_closed() -> None:
    """Verify one priced config_groups role cannot mask an unpriced weight role."""
    base_cfg = load_locked_config("glm_5_2_fp8.json")
    w_int8: dict[str, object] = {"num_bits": 8, "type": "int"}
    dense_ok: dict[str, object] = {"targets": ["Linear"], "weights": w_int8}
    moe_ok: dict[str, object] = {"targets": ["MoE"], "weights": w_int8}
    both_fmt: dict[str, object] = {
        "targets": ["Linear", "MoE"],
        "format": "int-quantized",
    }
    unpriced_specs: tuple[dict[str, object], ...] = (
        {"format": "int-quantized"},
        {"format": "float-quantized"},
        {"format": "pack-quantized"},
        {"quant_algo": "modelopt"},
        {"weights": {"type": "int"}},
        {"weights": {}},
        {"weights": {"quant_algo": "modelopt"}},
    )
    bad_cases: list[tuple[dict[str, object], str]] = [
        (
            {
                "quant_method": "compressed-tensors",
                "config_groups": {"g0": dense_ok, "g1": {"targets": ["MoE"], **spec}},
            },
            "g1",
        )
        for spec in unpriced_specs
    ]
    bad_cases.extend(
        (
            {
                "quant_method": "compressed-tensors",
                kv_key: "fp8",
                "config_groups": {
                    "g0": dense_ok,
                    "g1": {"targets": ["MoE"], "format": "int-quantized"},
                },
            },
            "g1",
        )
        for kv_key in ("kv_cache_scheme", "kv_cache_dtype", "kv_cache_quant_algo")
    )
    bad_cases.extend(
        [
            (
                {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g0": {"targets": ["Linear"], "format": "int-quantized"},
                        "g1": moe_ok,
                    },
                },
                "g0",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g0": dense_ok,
                        "g1": {"targets": ["Linear"], "format": "int-quantized"},
                    },
                },
                "g1",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g0": dense_ok,
                        "g1": {"format": "int-quantized"},
                    },
                },
                "g1",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "expert_dtype": "fp4",
                    "config_groups": {"g0": both_fmt},
                },
                "g0",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "dense_dtype": "fp4",
                    "config_groups": {"g0": both_fmt},
                },
                "g0",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "dense_dtype": "fp4",
                    "config_groups": {
                        "g0": {"targets": ["Linear"], "format": "int-quantized"}
                    },
                },
                "g0",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "dense_dtype": "nvfp4",
                    "config_groups": {
                        "g0": {"targets": ["Linear"], "format": "int-quantized"}
                    },
                },
                "g0",
            ),
            (
                {
                    "quant_method": "compressed-tensors",
                    "dense_dtype": "fp4",
                    "config_groups": {
                        "g0": dense_ok,
                        "g1": {"targets": ["Linear"], "format": "int-quantized"},
                    },
                },
                "g1",
            ),
        ]
    )
    for qcfg, bad_group in bad_cases:
        _assert_mixed_group_rejected(base_cfg, qcfg, bad_group)

    def _parse(qcfg: dict[str, object]) -> Dtypes:
        """Parse quantization_config without TPU serving-bound overrides."""
        return rf.dtypes_from_hf_config(
            {"torch_dtype": "bfloat16", "quantization_config": qcfg},
            serving_bound=False,
        )

    both_priced = _parse(
        {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "g0": dense_ok,
                "g1": {"targets": ["MoE"], "format": "fp8-quantized"},
            },
        }
    )
    assert both_priced.w_dense == pytest.approx(rf_constants.INT8_BYTES)
    assert both_priced.w_expert == pytest.approx(rf_constants.FP8_BYTES)
    expert_only = _parse(
        {"quant_method": "compressed-tensors", "config_groups": {"g0": moe_ok}}
    )
    assert expert_only.w_dense == pytest.approx(rf_constants.BF16_BYTES)
    assert expert_only.w_expert == pytest.approx(rf_constants.INT8_BYTES)
    act_only = _parse(
        {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "g0": dense_ok,
                "g1": {"targets": ["MoE"], "input_activations": w_int8},
            },
        }
    )
    assert act_only.act == "a8"
    assert act_only.w_expert == pytest.approx(rf_constants.BF16_BYTES)
    null_weights = _parse(
        {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "g0": dense_ok,
                "g1": {"targets": ["MoE"], "weights": None},
            },
        }
    )
    assert null_weights.w_dense == pytest.approx(rf_constants.INT8_BYTES)
    assert null_weights.w_expert == pytest.approx(rf_constants.BF16_BYTES)
    top_dense_with_moe = _parse(
        {
            "quant_method": "compressed-tensors",
            "dense_dtype": "fp4",
            "config_groups": {
                "g0": {"targets": ["Linear"], "format": "int-quantized"},
                "g1": moe_ok,
            },
        }
    )
    assert top_dense_with_moe.w_dense == pytest.approx(rf_constants.MXFP4_BYTES)
    assert top_dense_with_moe.w_expert == pytest.approx(rf_constants.INT8_BYTES)
    top_dense_and_expert = _parse(
        {
            "quant_method": "compressed-tensors",
            "dense_dtype": "fp4",
            "expert_dtype": "fp4",
            "config_groups": {"g0": {"targets": ["Linear"], "format": "int-quantized"}},
        }
    )
    assert top_dense_and_expert.w_dense == pytest.approx(rf_constants.MXFP4_BYTES)
    assert top_dense_and_expert.w_expert == pytest.approx(rf_constants.MXFP4_BYTES)
    top_expert = _parse(
        {
            "quant_method": "compressed-tensors",
            "expert_dtype": "fp4",
            "config_groups": {
                "g0": dense_ok,
                "g1": {"targets": ["MoE"], "format": "int-quantized"},
            },
        }
    )
    assert top_expert.w_expert == pytest.approx(rf_constants.MXFP4_BYTES)
    top_both = _parse(
        {
            "quant_method": "compressed-tensors",
            "dense_dtype": "fp4",
            "expert_dtype": "fp4",
            "config_groups": {"g0": both_fmt},
        }
    )
    assert top_both.w_dense == pytest.approx(rf_constants.MXFP4_BYTES)
    assert top_both.w_expert == pytest.approx(rf_constants.MXFP4_BYTES)


def test_block_parallel_and_multilayer_mtp_draft_cost() -> None:
    """Verify block-parallel and multi-layer MTP draft module costing."""
    synth_moe_mtp_cfg = {
        "model_type": "qwen3_5_moe",
        "hidden_size": 4096,
        "num_hidden_layers": 8,
        "layer_types": ["full_attention"] * 8,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1024,
        "mtp_num_hidden_layers": 2,
        "mtp_intermediate_size": 6144,
        "block_parallel": True,
        "vocab_size": 64000,
    }
    geom_bp = _from_hf_config_dry_run(synth_moe_mtp_cfg)
    geom_seq = replace(geom_bp, block_parallel=1)
    assert geom_bp.block_parallel == 2
    assert geom_bp.mtp_inter == 6144
    parallel = Parallel(tp=8)
    dtypes = Dtypes()
    opts_dt = FloorOptions(dtypes=dtypes)
    mods_seq = pass_costs(
        geom_seq, parallel, StepShape(batch=4, rows_per_seq=1), dtypes
    )
    mods_bp = pass_costs(geom_bp, parallel, StepShape(batch=4, rows_per_seq=1), dtypes)
    assert (
        sum(module.n_collectives for module in mods_seq)
        - sum(module.n_collectives for module in mods_bp)
        == 8
    )
    spec = SpecShape(batch=4, context=2048, spec_k=2)
    cyc_dense_mtp = spec_cycle_floor(geom_bp, CHIPS["tpu7x"], parallel, spec, opts_dt)
    cyc_moe_mtp = spec_cycle_floor(
        replace(geom_bp, mtp_inter=0), CHIPS["tpu7x"], parallel, spec, opts_dt
    )
    assert any(module.name == "draft_mlp" for module in cyc_dense_mtp.modules)
    assert not any(module.name == "draft_moe" for module in cyc_dense_mtp.modules)
    assert any(module.name == "draft_moe" for module in cyc_moe_mtp.modules)
    cyc_mtp1 = spec_cycle_floor(
        replace(geom_bp, mtp_layers=1), CHIPS["tpu7x"], parallel, spec, opts_dt
    )
    draft_mlp_2 = next(
        module for module in cyc_dense_mtp.modules if module.name == "draft_mlp"
    )
    draft_mlp_1 = next(
        module for module in cyc_mtp1.modules if module.name == "draft_mlp"
    )
    draft_fc_2 = next(
        module for module in cyc_dense_mtp.modules if module.name == "draft_fc"
    )
    draft_fc_1 = next(
        module for module in cyc_mtp1.modules if module.name == "draft_fc"
    )
    assert draft_mlp_2.hbm_bytes == pytest.approx(draft_mlp_1.hbm_bytes, rel=1e-09)
    assert draft_fc_2.hbm_bytes == pytest.approx(draft_fc_1.hbm_bytes, rel=1e-09)
    seq_layout = SeqKvLayout(1, 1024)
    bd_mtp2 = rf.hbm_breakdown_per_core_bytes(geom_bp, dtypes, parallel, seq_layout)
    bd_mtp1 = rf.hbm_breakdown_per_core_bytes(
        replace(geom_bp, mtp_layers=1), dtypes, parallel, seq_layout
    )
    bd_mtp0 = rf.hbm_breakdown_per_core_bytes(
        replace(geom_bp, mtp_layers=0), dtypes, parallel, seq_layout
    )
    assert bd_mtp2.weights - bd_mtp0.weights == pytest.approx(
        2.0 * (bd_mtp1.weights - bd_mtp0.weights), rel=1e-09
    )
    bd_moe = rf.hbm_breakdown_per_core_bytes(
        replace(geom_bp, mtp_inter=0), dtypes, parallel, seq_layout
    )
    assert bd_mtp2.weights < bd_moe.weights


@pytest.mark.parametrize("fixture_name", ("glm_5_2_fp8.json", "glm_5_2_nvfp4.json"))
def test_spec_cycle_floor_dsa_shared_indexer_and_pp_zero_draft_p2p(
    fixture_name: str,
) -> None:
    """Verify GLM-5.2 draft DSA respects shared indexer and omits draft pp_p2p."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    spec = SpecShape(batch=16, context=8192, spec_k=1)
    cyc = spec_cycle_floor(
        bundle.geometry,
        chip,
        Parallel(tp=8, ep=8, moe="ep"),
        spec,
        FloorOptions(dtypes=bundle.dtypes, topology=TOPOLOGIES["2x2x1"]),
    )
    mods_by_name = {module.name: module for module in cyc.modules}
    target_dsa = mods_by_name["dsa"]
    draft_dsa = mods_by_name["draft_dsa"]
    # Draft layer shares the indexer (idx_scale=0), so 1 draft layer stays
    # well below 2x of the average per-layer target DSA HBM footprint.
    avg_target_layer_hbm = target_dsa.hbm_bytes / float(bundle.geometry.num_layers)
    assert draft_dsa.hbm_bytes < 2.0 * avg_target_layer_hbm

    cyc_pp = spec_cycle_floor(
        bundle.geometry,
        chip,
        Parallel(tp=4, pp=4),
        SpecShape(batch=4, context=2048, spec_k=3),
        FloorOptions(dtypes=bundle.dtypes, topology=TOPOLOGIES["2x2x2"]),
    )
    for module in cyc_pp.modules:
        if module.name.startswith("draft_"):
            assert all(coll.name != "pp_p2p" for coll in module.collectives)


def test_joint_orthogonal_placement_avoids_same_axis_collision() -> None:
    """Verify joint placement assigns TP4 and PCP4 on 2x2x2 to disjoint axes."""
    unit_chip = replace(
        CHIPS["tpu7x"],
        name="unit_ici",
        ici_bw=300.0e9,
        ici_link_bw=100.0e9,
        d2d_bw=600.0e9,
        ici_hop_latency_s=0.0,
    )
    topo = TOPOLOGIES["2x2x2"]
    coll_cfg = CollectiveConfig(algo="one_shot", ranks_per_chip=2)
    out_ar = make("out_ar", "ar", 100.0, 4, coll_cfg)
    pcp_ag = make("pcp_kv_ag", "ag", 200.0, 4, coll_cfg)
    mod_tp = ModuleCost(
        name="attn_tp",
        hbm_bytes=0.0,
        fp8_flops=0.0,
        bf16_flops=0.0,
        collectives=(out_ar,),
        unique_collectives=((out_ar, 1),),
    )
    mod_pcp = ModuleCost(
        name="attn_pcp",
        hbm_bytes=0.0,
        fp8_flops=0.0,
        bf16_flops=0.0,
        collectives=(pcp_ag,),
        unique_collectives=((pcp_ag, 1),),
    )
    floor_joint = combine_modules(
        (mod_tp, mod_pcp),
        unit_chip,
        topology=topo,
        parallel=Parallel(tp=4, pcp=4),
    )
    # Disjoint placement finishes in <= 1.50 ns (never 2.00 ns collided on one axis).
    assert floor_joint.coll_bound_s <= 1.5e-9 + 1e-18


def test_hf_loader_quantization_heterogeneous_int4_kv_and_local_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify W4A4 a4, heterogeneous groups, int4 KV, unknown KV, and local path."""
    hetero_cfg: dict[str, object] = {
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "group_dense": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float"},
                    "input_activations": {"num_bits": 8, "type": "float"},
                },
                "group_experts": {
                    "targets": ["experts"],
                    "weights": {"num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": {"num_bits": 4, "type": "float"},
                },
            },
        },
    }
    hetero_dt = rf.dtypes_from_hf_config(hetero_cfg)
    assert hetero_dt.w_dense == pytest.approx(rf_constants.FP8_BYTES)
    assert hetero_dt.w_dense_dtype == "fp8"
    assert hetero_dt.w_expert == pytest.approx(rf_constants.NVFP4_BYTES)
    assert hetero_dt.w_expert_dtype == "nvfp4"
    assert hetero_dt.act == "a4"

    int4_kv_dt = rf.dtypes_from_hf_config(
        {
            "torch_dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "fp8",
                "kv_cache_scheme": {"type": "int", "num_bits": 4},
            },
        }
    )
    assert int4_kv_dt.kv == pytest.approx(rf_constants.FP4_BYTES)
    assert int4_kv_dt.kv_dtype == "int4"

    for bad_kv in ("v8_custom", "unknown_kv_scheme"):
        with pytest.raises(ValueError, match="Unsupported kv_cache_scheme"):
            rf.dtypes_from_hf_config(
                {
                    "torch_dtype": "bfloat16",
                    "quantization_config": {
                        "quant_method": "fp8",
                        "kv_cache_scheme": bad_kv,
                    },
                }
            )

    local_model_dir = tmp_path / "models" / "qwen_local"
    local_model_dir.mkdir(parents=True)
    (local_model_dir / "config.json").write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    loaded_cfg, loaded_ident = rf.load_hf_config_with_identity("models/qwen_local")
    assert loaded_cfg["model_type"] == "qwen3_5_moe"
    assert loaded_ident.model_type == "qwen3_5_moe_text"


def test_ep_busiest_experts_large_n_and_plan_rejects_nonpositive_concurrency() -> None:
    """Verify large-N log-space binomial PMF stays finite and plan guards conc <= 0."""
    busiest = ep_busiest_experts(
        num_experts=256,
        top_k=8,
        rows=2000,
        ranks=64,
    )
    assert busiest > 0.0
    assert busiest <= 256.0 / 64.0

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    with pytest.raises(ValueError, match="concurrency must be positive"):
        plan(
            bundle.geometry,
            CHIPS["tpu7x"],
            Parallel(tp=8),
            bundle.dtypes,
            ServingRequest(context=2048, concurrencies=[0]),
        )


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize(
    ("topology_name", "tp_degree", "ep_degree"),
    (
        ("2x2x1", 8, 8),
        ("2x2x2", 8, 16),
        ("2x2x4", 8, 32),
        ("2x4x4", 8, 64),
        ("4x4x4", 8, 128),
    ),
)
def test_locked_fixtures_across_all_topologies_respect_floor_ordering(
    fixture_name: str,
    topology_name: str,
    tp_degree: int,
    ep_degree: int,
) -> None:
    """Verify hard_floor <= envelope_floor <= serial_estimate across all 4x5 cases."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES[topology_name]
    dp_degree = max(1, ep_degree // tp_degree)
    parallel = Parallel(tp=tp_degree, dp=dp_degree, ep=ep_degree, moe="ep")
    floor = step_floor(
        bundle.geometry,
        chip,
        parallel,
        StepShape(batch=8, rows_per_seq=1, context=4096),
        FloorOptions(dtypes=bundle.dtypes, topology=topology),
    )
    assert 0.0 < floor.hard_floor_s <= floor.envelope_floor_s + 1e-12
    assert floor.envelope_floor_s <= floor.serial_estimate_s + 1e-12
    rows = plan(
        bundle.geometry,
        chip,
        parallel,
        bundle.dtypes,
        ServingRequest(context=4096, concurrencies=[8]),
        topologies={topology_name: topology},
    )
    assert len(rows) == 1
    assert rows[0].hard_floor_ms > 0.0
    assert rows[0].output_tput_ceil_per_chip > 0.0


def test_spec_cycle_floor_reduces_kv_read_with_shared_prefix_tokens() -> None:
    """Verify spec_cycle_floor forwards shared_prefix_tokens to cut exact GQA KV HBM."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    tp_deg = 8
    batch_sz = 8
    spec_k = 3
    ctx_tokens = 8192
    shared_tokens = 4096
    parallel = Parallel(tp=tp_deg, ep=tp_deg, moe="ep")
    opts = FloorOptions(dtypes=bundle.dtypes, topology=TOPOLOGIES["2x2x1"])
    no_share = rf.spec_cycle_floor(
        bundle.geometry,
        chip,
        parallel,
        rf.SpecShape(
            batch=batch_sz, spec_k=spec_k, context=ctx_tokens, shared_prefix_tokens=0
        ),
        opts,
    )
    with_share = rf.spec_cycle_floor(
        bundle.geometry,
        chip,
        parallel,
        rf.SpecShape(
            batch=batch_sz,
            spec_k=spec_k,
            context=ctx_tokens,
            shared_prefix_tokens=shared_tokens,
        ),
        opts,
    )
    assert with_share.hard_floor_s < no_share.hard_floor_s
    assert with_share.serial_estimate_s == pytest.approx(no_share.serial_estimate_s)

    no_mods = {mod.name: mod for mod in no_share.modules}
    with_mods = {mod.name: mod for mod in with_share.modules}
    counts = rf.count_layer_types(bundle.geometry)
    kv_tok_b = kv_bytes_per_token_per_layer(
        bundle.geometry,
        bundle.dtypes,
        parallel,
        "gqa",
        physical=False,
        chip=chip,
    )
    saved_tokens = float((batch_sz - 1) * shared_tokens)
    expected_gqa_delta = float(counts.eff_gqa) * saved_tokens * kv_tok_b
    expected_draft_gqa_delta = float(spec_k) * saved_tokens * kv_tok_b
    assert (no_mods["gqa"].strict_hbm_bytes - with_mods["gqa"].strict_hbm_bytes) == (
        pytest.approx(expected_gqa_delta, rel=1e-9)
    )
    assert (
        no_mods["draft_gqa"].strict_hbm_bytes - with_mods["draft_gqa"].strict_hbm_bytes
    ) == pytest.approx(expected_draft_gqa_delta, rel=1e-9)


def test_dtypes_from_hf_config_tpu_serving_bound_and_hf_config_diffs() -> None:
    """Verify TPU serving-bound KV/GDN state policy and HF diff tracking."""
    qwen_fp8_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    qwen_nvfp4_cfg = load_locked_config("qwen3_5_397b_nvfp4.json")
    glm_fp8_cfg = load_locked_config("glm_5_2_fp8.json")
    glm_nvfp4_cfg = load_locked_config("glm_5_2_nvfp4.json")

    qwen_bound = rf.dtypes_from_hf_config(qwen_fp8_cfg)
    assert qwen_bound.kv == pytest.approx(rf_constants.FP8_BYTES)
    assert qwen_bound.kv_dtype == "fp8"
    assert qwen_bound.kv_source == "tpu_serving_bound"
    assert qwen_bound.state == pytest.approx(rf_constants.BF16_BYTES)
    assert qwen_bound.state_dtype == "bf16"
    assert qwen_bound.state_source == "tpu_serving_bound"
    assert tuple(d.field for d in qwen_bound.hf_config_diffs) == (
        "kv_dtype",
        "state_dtype",
    )
    assert all(d.source == "tpu_serving_bound" for d in qwen_bound.hf_config_diffs)

    qwen_raw = rf.dtypes_from_hf_config(qwen_fp8_cfg, serving_bound=False)
    assert qwen_raw.kv == pytest.approx(rf_constants.BF16_BYTES)
    assert qwen_raw.state == pytest.approx(rf_constants.FP32_BYTES)
    assert qwen_raw.state_dtype == "float32"
    assert qwen_raw.state_source in ("config", "default")
    assert qwen_raw.hf_config_diffs == ()

    qwen_nvfp4_bound = rf.dtypes_from_hf_config(qwen_nvfp4_cfg)
    assert qwen_nvfp4_bound.kv_source == "quantization_config"
    assert qwen_nvfp4_bound.state_source == "tpu_serving_bound"
    assert tuple(d.field for d in qwen_nvfp4_bound.hf_config_diffs) == ("state_dtype",)

    glm_bound = rf.dtypes_from_hf_config(glm_fp8_cfg)
    assert glm_bound.kv_source == "tpu_serving_bound"
    assert glm_bound.state == pytest.approx(rf_constants.FP32_BYTES)
    assert tuple(d.field for d in glm_bound.hf_config_diffs) == ("kv_dtype",)

    glm_nvfp4_bound = rf.dtypes_from_hf_config(glm_nvfp4_cfg)
    assert glm_nvfp4_bound.kv_source == "quantization_config"
    assert glm_nvfp4_bound.hf_config_diffs == ()

    no_fp8_chip = replace(CHIPS["tpu7x"], fp8_flops=0.0, supports_fp8_matmul=False)
    glm_no_fp8 = rf.dtypes_from_hf_config(glm_fp8_cfg, chip=no_fp8_chip)
    assert glm_no_fp8.kv == pytest.approx(rf_constants.BF16_BYTES)
    assert glm_no_fp8.kv_source == "default"
    assert glm_no_fp8.hf_config_diffs == ()

    parser = cli.build_parser()
    restored_ns = parser.parse_args(
        [
            "solve",
            "--config",
            "unused.json",
            "--max-chips",
            "4",
            "--kv-dtype",
            "bf16",
            "--state-dtype",
            "fp32",
        ]
    )
    restored = cli.resolve_dtypes_from_args(
        restored_ns, qwen_fp8_cfg, chip=CHIPS["tpu7x"]
    )
    assert restored.kv == pytest.approx(rf_constants.BF16_BYTES)
    assert restored.state == pytest.approx(rf_constants.FP32_BYTES)
    assert restored.kv_source == "flag"
    assert restored.state_source == "flag"
    assert restored.hf_config_diffs == ()

    int8_ns = parser.parse_args(
        [
            "solve",
            "--config",
            "unused.json",
            "--max-chips",
            "4",
            "--kv-dtype",
            "int8",
        ]
    )
    int8_override = cli.resolve_dtypes_from_args(
        int8_ns, qwen_fp8_cfg, chip=CHIPS["tpu7x"]
    )
    kv_diffs = [d for d in int8_override.hf_config_diffs if d.field == "kv_dtype"]
    assert len(kv_diffs) == 1
    assert kv_diffs[0].source == "flag"
    assert kv_diffs[0].effective == "int8"


def test_glm52_mtp_weights_exclude_unshared_indexer() -> None:
    """Verify GLM-5.2 MTP weight bytes use draft_attn_geom without base indexer leak."""
    tp_deg = 8
    parallel = Parallel(tp=tp_deg)
    chip = CHIPS["tpu7x"]
    for fixture_name in ("glm_5_2_fp8.json", "glm_5_2_nvfp4.json"):
        bundle = load_locked_bundle(fixture_name)
        geom = bundle.geometry
        assert geom.mtp_layers == 1
        assert geom.index_share_for_mtp_iteration is True

        with_mtp = hbm_footprint_per_core_bytes(
            geom, bundle.dtypes, parallel, SeqKvLayout(0, 0), chip=chip
        )
        without_mtp = hbm_footprint_per_core_bytes(
            replace(geom, mtp_layers=0),
            bundle.dtypes,
            parallel,
            SeqKvLayout(0, 0),
            chip=chip,
        )
        actual_mtp_bytes = with_mtp - without_mtp

        draft_attn_geom = replace(
            geom,
            num_layers=1,
            layer_types=("dsa",),
            indexer_types=("shared",),
        )
        mtp_dtypes = (
            replace(
                bundle.dtypes,
                w_dense=bundle.dtypes.w_mtp,
                w_expert=bundle.dtypes.w_mtp,
            )
            if bundle.dtypes.w_mtp is not None
            else bundle.dtypes
        )
        expected_mtp_att = compute_w_attn(
            draft_attn_geom,
            mtp_dtypes,
            replace(parallel, pp=1),
            rf.count_layer_types(draft_attn_geom),
        )
        expected_mtp_fc = (
            float(2 * geom.hidden * geom.hidden) * bundle.dtypes.w_aux / float(tp_deg)
        )
        w_ffn, w_dense_ffn = compute_w_ffn(geom, mtp_dtypes, parallel)
        n_moe_ffn, _ = geom.ffn_layer_counts()
        expected_mtp_ffn = (w_ffn - w_dense_ffn) / float(n_moe_ffn)
        expected_mtp_bytes = expected_mtp_fc + expected_mtp_att + expected_mtp_ffn
        assert actual_mtp_bytes == pytest.approx(expected_mtp_bytes, rel=1e-9)

        # Confirm unshared "full" base-layer indexers do not leak into the draft layer.
        no_full_idx_geom = replace(
            geom,
            indexer_types=("shared",) * geom.num_layers,
        )
        without_full_idx_mtp = hbm_footprint_per_core_bytes(
            no_full_idx_geom, bundle.dtypes, parallel, SeqKvLayout(0, 0), chip=chip
        ) - hbm_footprint_per_core_bytes(
            replace(no_full_idx_geom, mtp_layers=0),
            bundle.dtypes,
            parallel,
            SeqKvLayout(0, 0),
            chip=chip,
        )
        assert actual_mtp_bytes == pytest.approx(without_full_idx_mtp, rel=1e-9)


def test_unpadded_prefill_capacity_bound_keeps_sampled_lm_head_rows() -> None:
    """Unpadded prefill capacity strips weights and keeps 1 sampled LM-head row."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(
        tp=8,
        dp=1,
        ep=8,
        moe="ep",
        moe_dispatch="ag_ep",
        ranks_per_chip=topology.cores_per_chip,
    )
    short_shape = StepShape(
        batch=0, rows_per_seq=1, context=0, prefill_tokens=1024, prefix_hit_rate=0.0
    )
    long_shape = StepShape(
        batch=0, rows_per_seq=1, context=0, prefill_tokens=8192, prefix_hit_rate=0.0
    )
    short_lm = modules_by_name(
        geometry, parallel, short_shape, dtypes, unpadded_linear=True, chip=chip
    )["lm_head"]
    long_lm = modules_by_name(
        geometry, parallel, long_shape, dtypes, unpadded_linear=True, chip=chip
    )["lm_head"]
    assert short_lm.bf16_flops > 0.0
    assert short_lm.ici_bytes > 0.0
    assert short_lm.bf16_flops == pytest.approx(long_lm.bf16_flops, rel=0, abs=0)
    assert short_lm.ici_bytes == pytest.approx(long_lm.ici_bytes, rel=0, abs=0)

    zero_lm = modules_by_name(
        geometry,
        parallel,
        StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=0),
        dtypes,
        unpadded_linear=True,
        chip=chip,
    )["lm_head"]
    assert zero_lm.bf16_flops == 0.0
    assert zero_lm.vector_flops == 0.0
    assert zero_lm.ici_bytes == 0.0

    unp_with_w = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        short_shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology, zero_weights=False),
    )
    unp_short = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        short_shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology, zero_weights=True),
    )
    unp_long = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        long_shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology, zero_weights=True),
    )
    no_vocab_geom = replace(geometry, vocab=0)
    no_vocab_short = unpadded_strict_resource_buckets(
        no_vocab_geom,
        chip,
        parallel,
        short_shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology, zero_weights=True),
    )
    no_vocab_long = unpadded_strict_resource_buckets(
        no_vocab_geom,
        chip,
        parallel,
        long_shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology, zero_weights=True),
    )
    assert all(val >= 0.0 for val in unp_short[:3])
    assert unp_short[0] < unp_with_w[0]
    assert unp_short[0] == pytest.approx(no_vocab_short[0], rel=1e-12)
    expected_lm_matmul_s = short_lm.strict_bf16_flops / chip.bf16_flops
    assert (unp_short[1] - no_vocab_short[1]) == pytest.approx(
        expected_lm_matmul_s, rel=1e-12
    )
    assert (unp_long[1] - no_vocab_long[1]) == pytest.approx(
        expected_lm_matmul_s, rel=1e-12
    )
    assert unp_long[1] > unp_short[1]


def test_unpadded_strict_buckets_uses_mtp_dtypes_for_nvfp4() -> None:
    """Verify unpadded strict buckets resolve BF16 MTP weights on NVFP4 checkpoints."""
    bundle = load_locked_bundle("qwen3_5_397b_nvfp4.json")
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=topology.num_cores, ep=topology.num_cores)
    decode_shape = StepShape(
        batch=64,
        rows_per_seq=4,
        context=4096,
        state_writes=4,
    )
    assert bundle.dtypes.w_mtp is not None
    assert bundle.dtypes.w_mtp > bundle.dtypes.w_expert
    same_weight_dtypes = replace(bundle.dtypes, w_mtp=bundle.dtypes.w_expert)

    hbm_with_mtp, matmul_with_mtp, _, _ = unpadded_strict_resource_buckets(
        bundle.geometry,
        chip,
        parallel,
        decode_shape,
        UnpaddedFloorOptions(dtypes=bundle.dtypes, spec_k=3, zero_weights=False),
    )
    hbm_without_mtp, matmul_without_mtp, _, _ = unpadded_strict_resource_buckets(
        bundle.geometry,
        chip,
        parallel,
        decode_shape,
        UnpaddedFloorOptions(dtypes=same_weight_dtypes, spec_k=3, zero_weights=False),
    )
    assert hbm_with_mtp > hbm_without_mtp
    assert matmul_with_mtp > matmul_without_mtp

    _, _, vec_zero_with_mtp, _ = unpadded_strict_resource_buckets(
        bundle.geometry,
        chip,
        parallel,
        decode_shape,
        UnpaddedFloorOptions(dtypes=bundle.dtypes, spec_k=3, zero_weights=True),
    )
    _, _, vec_zero_without_mtp, _ = unpadded_strict_resource_buckets(
        bundle.geometry,
        chip,
        parallel,
        decode_shape,
        UnpaddedFloorOptions(dtypes=same_weight_dtypes, spec_k=3, zero_weights=True),
    )
    assert vec_zero_with_mtp == pytest.approx(vec_zero_without_mtp, rel=1e-9)


def test_routed_moe_min_unpack_vector_flops_matches_module_layout() -> None:
    """Shared routed-MoE unpack helper matches pass_costs and zero_weights stripping."""
    bundle = load_locked_bundle("qwen3_5_397b_nvfp4.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    native_fp4_chip = replace(chip, fp4_flops=2e15)
    parallel = Parallel(
        tp=8,
        dp=1,
        ep=8,
        moe="ep",
        moe_dispatch="ag_ep",
        ranks_per_chip=chip.cores_per_chip,
    )
    assert (
        routed_moe_min_unpack_vector_flops(
            geometry, parallel, dtypes, chip=chip, active_rows=0
        )
        == 0.0
    )
    unpack_active = routed_moe_min_unpack_vector_flops(
        geometry, parallel, dtypes, chip=chip, active_rows=4
    )
    assert unpack_active > 0.0
    active_shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    moe_with_rows = modules_by_name(
        geometry,
        parallel,
        active_shape,
        dtypes,
        unpadded_linear=True,
        chip=chip,
    )["moe"]
    moe_no_unpack = modules_by_name(
        geometry,
        parallel,
        active_shape,
        dtypes,
        unpadded_linear=True,
        chip=native_fp4_chip,
    )["moe"]
    moe_zero_rows = modules_by_name(
        geometry,
        parallel,
        StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=0),
        dtypes,
        unpadded_linear=True,
        chip=chip,
    )["moe"]
    assert moe_zero_rows.strict_vector_flops == 0.0
    assert moe_with_rows.strict_vector_flops - moe_no_unpack.strict_vector_flops == (
        pytest.approx(unpack_active, rel=1e-12)
    )
    _, _, vec_s_zero_chip, _ = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        active_shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True),
    )
    _, _, vec_s_zero_native, _ = unpadded_strict_resource_buckets(
        geometry,
        native_fp4_chip,
        parallel,
        active_shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=True),
    )
    _, _, vec_s_full_chip, _ = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        active_shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=False),
    )
    _, _, vec_s_full_native, _ = unpadded_strict_resource_buckets(
        geometry,
        native_fp4_chip,
        parallel,
        active_shape,
        UnpaddedFloorOptions(dtypes=dtypes, zero_weights=False),
    )
    assert vec_s_zero_chip == pytest.approx(vec_s_zero_native, rel=1e-12)
    assert vec_s_full_chip > vec_s_full_native


def test_pp_p2p_contention_preserves_floor_le_serial() -> None:
    """Verify concurrent pp_p2p keeps coll_bound_s <= chain_s and floor <= serial."""
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    parallel = Parallel(tp=1, dp=4, ep=1, pp=2, moe="tp_slice")
    shape = StepShape(batch=0, rows_per_seq=0, context=0, prefill_tokens=4096)
    floor = step_floor(
        bundle.geometry,
        chip,
        parallel,
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    assert floor.coll_bound_s <= floor.chain_s
    assert floor.hard_floor_s <= floor.serial_estimate_s

    payload_bytes = float(128 * 1024 * 1024)
    p2p_coll = make(
        "pp_p2p",
        "p2p",
        payload_bytes,
        2,
        CollectiveConfig("one_shot", chip.cores_per_chip),
    )
    mod = ModuleCost(
        name="p2p_only",
        hbm_bytes=0.0,
        fp8_flops=0.0,
        bf16_flops=0.0,
        collectives=(p2p_coll,),
        unique_collectives=((p2p_coll, 1),),
    )
    isolated = combine_modules((mod,), chip, topology=topo, parallel=parallel)
    assert isolated.coll_bound_s <= isolated.chain_s
    assert isolated.hard_floor_s <= isolated.serial_estimate_s
    conc_two = 2
    t_single = torus_collective_s(
        "p2p", payload_bytes, (1, 2, 1, 1), chip, topo, concurrent_groups_per_chip=1
    )
    t_double = torus_collective_s(
        "p2p",
        payload_bytes,
        (1, 2, 1, 1),
        chip,
        topo,
        concurrent_groups_per_chip=conc_two,
    )
    assert t_double > t_single


def test_collective_placement_caps_intra_chip_at_ranks_per_chip() -> None:
    """Verify ranks_per_chip < cores_per_chip forbids intra-chip D2D cut placement."""
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    floor_rpc1 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=2, ranks_per_chip=1),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    floor_rpc2 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=2, ranks_per_chip=2),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    min_ici_over_d2d_ratio = 2.0
    assert floor_rpc1.link_load.d2d_bytes == 0.0
    assert floor_rpc1.coll_bound_s > floor_rpc2.coll_bound_s * min_ici_over_d2d_ratio
    assert floor_rpc1.coll_bound_s <= floor_rpc1.chain_s
    assert floor_rpc2.coll_bound_s <= floor_rpc2.chain_s

    floor_pp_rpc1 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=2, pp=2, ranks_per_chip=1),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    assert floor_pp_rpc1.link_load.d2d_bytes == 0.0
    assert floor_pp_rpc1.coll_bound_s <= floor_pp_rpc1.chain_s

    floor_mesh_rpc1 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=2, ranks_per_chip=1, mesh_axes=(2, 2, 1, 1)),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    assert floor_mesh_rpc1.link_load.d2d_bytes == 0.0
    assert floor_mesh_rpc1.coll_bound_s <= floor_mesh_rpc1.chain_s


def test_collective_placement_caps_intra_chip_without_topology() -> None:
    """Verify topology=None enforces ranks_per_chip cap over explicit mesh_axes."""
    chip = CHIPS["tpu7x"]
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    parallel = Parallel(tp=2, ranks_per_chip=1, mesh_axes=(2, 2, 1, 1))
    floor = step_floor(
        bundle.geometry,
        chip,
        parallel,
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=None),
    )
    assert floor.link_load.d2d_bytes == 0.0
    assert floor.coll_bound_s <= floor.chain_s
    assert submesh_for_group(4, None, 1, (2, 2, 1, 1)) == (1, 4, 1, 1)
    _, cut_submesh = min_collective_cut_bound_s(
        "ar",
        1024.0,
        4,
        chip,
        CutPlacementOptions(ranks_per_chip=1, topology=None, mesh_axes=(2, 2, 1, 1)),
    )
    assert cut_submesh == (1, 4, 1, 1)


def test_collective_placement_cap_with_single_rank_inner_group() -> None:
    """Verify ranks_per_chip cap decides placement when inner group is 1 rank."""
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)

    assert outer_submesh_for_group(2, 1, topo, ranks_per_chip=1) == (1, 2, 1, 1)
    assert outer_submesh_for_group(2, 1, topo, ranks_per_chip=2) == (2, 1, 1, 1)
    assert submesh_for_group(2, topo, ranks_per_chip=1) == (1, 2, 1, 1)
    _, cut_submesh = min_collective_cut_bound_s(
        "ar",
        1024.0,
        2,
        chip,
        CutPlacementOptions(topology=topo, ranks_per_chip=1),
    )
    assert cut_submesh[0] == 1

    floor_rpc1 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=1, dp=1, pp=2, ranks_per_chip=1),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    floor_rpc2 = step_floor(
        bundle.geometry,
        chip,
        Parallel(tp=1, dp=1, pp=2, ranks_per_chip=2),
        shape,
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    min_ici_over_d2d_ratio = 2.0
    assert floor_rpc1.link_load.d2d_bytes == 0.0
    assert any(v > 0.0 for v in floor_rpc1.link_load.vertex_mask_bytes)
    assert floor_rpc2.link_load.d2d_bytes > 0.0
    assert floor_rpc1.coll_bound_s > floor_rpc2.coll_bound_s * min_ici_over_d2d_ratio
    assert floor_rpc1.coll_bound_s <= floor_rpc1.chain_s
    assert floor_rpc2.coll_bound_s <= floor_rpc2.chain_s


def test_non_pp_offchip_contention_preserves_floor_le_serial() -> None:
    """Verify non-PP off-chip contention keeps coll_bound_s <= chain_s."""
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    parallel = Parallel(tp=2, dp=4, ranks_per_chip=2, mesh_axes=(1, 2, 1, 1))
    payload_bytes = float(64 * 1024 * 1024)
    tp_coll = make("tp_ar", "ar", payload_bytes, 2, CollectiveConfig("one_shot", 2))
    mod = ModuleCost(
        name="tp_only",
        hbm_bytes=0.0,
        fp8_flops=0.0,
        bf16_flops=0.0,
        collectives=(tp_coll,),
        unique_collectives=((tp_coll, 1),),
    )
    isolated = combine_modules((mod,), chip, topology=topo, parallel=parallel)
    assert isolated.coll_bound_s <= isolated.chain_s
    assert isolated.hard_floor_s <= isolated.serial_estimate_s

    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    for test_par, test_topo in (
        (parallel, topo),
        (Parallel(tp=2, dp=2, pp=2, ranks_per_chip=2, mesh_axes=(1, 2, 1, 1)), topo),
        (parallel, None),
    ):
        floor = step_floor(
            bundle.geometry,
            chip,
            test_par,
            shape,
            FloorOptions(dtypes=bundle.dtypes, topology=test_topo),
        )
        assert floor.coll_bound_s <= floor.chain_s
        assert floor.hard_floor_s <= floor.serial_estimate_s


def test_partition_pp_rejects_pp_exceeding_num_layers() -> None:
    """pp_stage_breakdowns and scale_pp_stage_floor reject invalid stage counts."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    geometry = from_hf_config(config)
    dtypes = rf.dtypes_from_hf_config(config)
    too_many_stages = geometry.num_layers + 4
    parallel = Parallel(tp=1, pp=too_many_stages, moe="tp_slice")
    part, breakdown, last_tot, ok = rf.pp_stage_breakdowns(
        geometry, dtypes, parallel, (1024, 1)
    )
    assert not ok
    assert part == ()
    assert breakdown.total == 0.0
    assert last_tot == 0.0
    chip = CHIPS["tpu7x"]
    shape = StepShape(batch=1, rows_per_seq=1, context=1024)
    opts = FloorOptions(dtypes=dtypes, topology=TOPOLOGIES["2x2x1"])
    with pytest.raises(ValueError, match="Invalid pp_part"):
        rf.scale_pp_stage_floor(
            geometry,
            chip,
            parallel,
            (shape, opts),
            (1,) * too_many_stages,
        )
    with pytest.raises(ValueError, match="Invalid pp_part"):
        rf.scale_pp_stage_floor(
            geometry,
            chip,
            Parallel(tp=1, pp=2, moe="tp_slice"),
            (shape, opts),
            (0, geometry.num_layers),
        )
    with pytest.raises(ValueError, match="cannot pack"):
        step_floor(geometry, chip, parallel, shape, opts)
    step_res = step_floor(
        geometry, chip, parallel, shape, FloorOptions(dtypes=dtypes, topology=None)
    )
    assert step_res.hard_floor_s > 0.0


def test_uneven_pp_step_floor_evaluates_exact_stage_slices() -> None:
    """scale_pp_stage_floor evaluates exact contiguous stage slices without ratio."""
    asym_cfg = hybrid_layer_config(
        "qwen3_5_397b_fp8.json",
        ["linear_attention"] * 6 + ["full_attention"] * 2,
    )
    geometry, dtypes = from_hf_config(asym_cfg), rf.dtypes_from_hf_config(asym_cfg)
    chip, topology = CHIPS["tpu7x"], TOPOLOGIES["2x2x1"]
    parallel = Parallel(
        tp=1, pp=2, moe="tp_slice", ranks_per_chip=topology.cores_per_chip
    )
    shape = StepShape(batch=0, rows_per_seq=0, prefill_tokens=2048, prefix_hit_rate=0.0)
    opts = FloorOptions(dtypes=dtypes, topology=topology)
    eps = 1e-12
    sf_uneven = rf.scale_pp_stage_floor(geometry, chip, parallel, (shape, opts), (7, 1))
    sf_even = step_floor(geometry, chip, parallel, shape, opts)
    assert sf_uneven.hard_floor_s <= sf_uneven.envelope_floor_s + eps
    assert sf_uneven.envelope_floor_s <= sf_uneven.serial_estimate_s + eps
    assert sf_uneven.serial_estimate_s > sf_even.serial_estimate_s
    assert any(mod.name == "gdn" for mod in sf_uneven.modules)
    assert any(mod.name == "embed" for mod in sf_uneven.modules)
    assert not any(mod.name == "lm_head" for mod in sf_uneven.modules)


def test_scale_pp_stage_floor_uniform_preserves_p2p_and_matrix_tile() -> None:
    """Uniform PP scale_pp_stage_floor preserves P2P and matrix-unit tiling."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip, topology = CHIPS["tpu7x"], TOPOLOGIES["2x2x1"]
    par3, eps = Parallel(tp=1, pp=3, ep=1), 1e-12
    shape = StepShape(batch=0, rows_per_seq=1, context=512, prefill_tokens=512)
    opts = FloorOptions(dtypes=bundle.dtypes, topology=None)
    sf_uniform = step_floor(bundle.geometry, chip, par3, shape, opts)
    sf_staged = rf.scale_pp_stage_floor(
        bundle.geometry, chip, par3, (shape, opts), (20, 20, 20)
    )
    assert sf_staged.ici_s > 0.0
    assert sf_staged.coll_bound_s > 0.0
    for field_name in (
        "hbm_s",
        "matmul_s",
        "vector_s",
        "ici_s",
        "chain_s",
        "coll_bound_s",
        "hard_floor_s",
    ):
        assert getattr(sf_staged, field_name) == pytest.approx(
            getattr(sf_uniform, field_name), rel=eps
        )
    assert sf_staged.serial_estimate_s <= sf_uniform.serial_estimate_s + eps
    assert not any(mod.name == "pp_p2p" for mod in sf_staged.modules)
    par4 = Parallel(tp=1, pp=4, ep=1)
    opts_topo = FloorOptions(dtypes=bundle.dtypes, topology=topology)
    sf_u4 = step_floor(bundle.geometry, chip, par4, shape, opts_topo)
    sf_s4 = rf.scale_pp_stage_floor(
        bundle.geometry, chip, par4, (shape, opts_topo), (15, 15, 15, 15)
    )
    for field_name in ("coll_bound_s", "ici_s", "chain_s"):
        assert getattr(sf_s4, field_name) == pytest.approx(
            getattr(sf_u4, field_name), rel=eps
        )


def test_kv_capacity_and_hit_rate_respects_w_base_b_delta() -> None:
    """Verify kv_capacity_and_hit_rate responds to uneven PP peak-stage w_base_b."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip, parallel = CHIPS["tpu7x"], Parallel(tp=1, pp=4, ep=1)
    b_kv_phys, fixed_kv_b = rf_memory.kv_bytes_per_core_parts(
        bundle.geometry, bundle.dtypes, parallel, 4096, chip=chip
    )
    base_w, extra_w = 50.0e9, 20.0e9
    fit_base = rf.KvFitInput(
        hbm_limit_b=95.0e9,
        w_base_b=base_w,
        b_kv_phys_core=b_kv_phys,
        offload_b_per_core=0.0,
        working_set_batch=1,
        kv_working_set_turns=1.0,
        ctx_full=4096,
        prefix_hit_rate=0.5,
        fixed_kv_per_seq_bytes=fixed_kv_b,
    )
    cap_base, _ = rf_memory.kv_capacity_and_hit_rate(
        bundle.geometry, bundle.dtypes, parallel, 1, fit_base, chip=chip
    )
    cap_heavy, _ = rf_memory.kv_capacity_and_hit_rate(
        bundle.geometry,
        bundle.dtypes,
        parallel,
        1,
        replace(fit_base, w_base_b=base_w + extra_w),
        chip=chip,
    )
    assert cap_base - cap_heavy == pytest.approx(extra_w / b_kv_phys, rel=1e-9)


def test_stage_kv_capacity_fixed_swa_and_hybrid_precedence() -> None:
    """Verify PP>1 stage_memory_parts handles SWA clamping and hybrid precedence."""
    parallel = Parallel(tp=1, pp=2, ep=1)
    resident = 4
    hit_rate = 0.8
    tol = 1e-9
    base_fit = rf.KvFitInput(
        hbm_limit_b=100.0e9,
        w_base_b=0.0,
        b_kv_phys_core=0.0,
        offload_b_per_core=12.0e9,
        working_set_batch=10,
        kv_working_set_turns=2.0,
        ctx_full=1024,
        prefix_hit_rate=hit_rate,
    )
    stage_loose = (50.0e9, 2.5e9, 0.0, 4.0e9)
    stage_tight = (70.0e9, 5.0e9, 0.0, 2.0e9)
    stage_over = (96.0e9, 3.0e9, 0.0, 3.0e9)
    stage_linear = (80.0e9, 1.0e9, 2.0e6, 0.5e9)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(base_fit, stage_memory_parts=(stage_tight, stage_loose)),
    )
    assert math.isinf(cap_tok)
    assert eff == pytest.approx(hit_rate * (11.0 / 20.0), rel=tol)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(base_fit, stage_memory_parts=(stage_loose, stage_over)),
    )
    assert math.isinf(cap_tok)
    assert eff == pytest.approx(hit_rate * (4.0 / 20.0), rel=tol)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(
            base_fit, working_set_batch=1, stage_memory_parts=(stage_loose, stage_over)
        ),
    )
    assert math.isinf(cap_tok)
    assert eff == pytest.approx(hit_rate, rel=tol)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(
            base_fit, working_set_batch=0, stage_memory_parts=(stage_loose, stage_over)
        ),
    )
    assert math.isinf(cap_tok)
    assert eff == pytest.approx(hit_rate, rel=tol)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(
            base_fit, prefix_hit_rate=0.0, stage_memory_parts=(stage_loose, stage_over)
        ),
    )
    assert math.isinf(cap_tok)
    assert eff == 0.0
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(base_fit, stage_memory_parts=(stage_linear, stage_over)),
    )
    assert cap_tok == pytest.approx(13_000.0, rel=tol)
    assert eff == pytest.approx(hit_rate * (13_000.0 / 20_480.0), rel=tol)
    cap_tok, eff = rf_memory.kv_capacity_and_hit_rate(
        WIDE_GEOM,
        EXAMPLE_FP8_DTYPES,
        parallel,
        resident,
        replace(base_fit, ctx_full=0, stage_memory_parts=(stage_linear, stage_over)),
    )
    assert cap_tok == pytest.approx(13_000.0, rel=tol)
    assert eff == pytest.approx(hit_rate, rel=tol)


def test_scale_pp_stage_floor_spec_k_normalizes_verify_shape() -> None:
    """scale_pp_stage_floor with spec_k>0 normalizes rows_per_seq and state_writes."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip, opts = CHIPS["tpu7x"], FloorOptions(dtypes=bundle.dtypes)
    shape_r1 = StepShape(batch=4, rows_per_seq=1, context=1024)
    shape_r4 = StepShape(batch=4, rows_per_seq=4, context=1024, state_writes=1)
    shape_sw4 = StepShape(batch=4, rows_per_seq=1, context=1024, state_writes=4)
    pp1_part = (bundle.geometry.num_layers,)
    pp2_part = balanced_pp_partition(bundle.geometry.num_layers, 2)
    f_pp1_r1 = rf.scale_pp_stage_floor(
        bundle.geometry,
        chip,
        Parallel(tp=8, pp=1),
        (shape_r1, opts),
        pp1_part,
        spec_k=3,
    )
    f_pp2_r1, f_pp2_r4, f_pp2_sw4 = [
        rf.scale_pp_stage_floor(
            bundle.geometry,
            chip,
            Parallel(tp=8, pp=2),
            (shp, opts),
            pp2_part,
            reduce="sum",
            spec_k=3,
        )
        for shp in (shape_r1, shape_r4, shape_sw4)
    ]
    assert f_pp2_r1.serial_estimate_s == pytest.approx(
        f_pp2_r4.serial_estimate_s, rel=1e-12
    )
    assert f_pp2_r1.hard_floor_s == pytest.approx(f_pp2_r4.hard_floor_s, rel=1e-12)
    assert f_pp2_sw4.hbm_s == pytest.approx(f_pp2_r4.hbm_s, rel=1e-12)
    assert f_pp2_r1.serial_estimate_s >= f_pp1_r1.serial_estimate_s
    assert f_pp2_r1.hbm_s == pytest.approx(f_pp1_r1.hbm_s, rel=1e-12)
