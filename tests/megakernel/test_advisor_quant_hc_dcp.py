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
"""Physics and parser tests for 4-bit KV, quantization, HC/mHC, and wide-DCP."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_ACT_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    make_chip,
    make_hf_config,
    make_profile,
    make_workload,
    measure_kv_context_delta_gb,
    scope_map,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    constants,
    models,
    roofline,
    specs,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_turboquant_4bit_slot_size_no_double_count() -> None:
    """Verify packed 4-bit TurboQuant slot holds K+V+meta without 2x double count."""
    expected_turboquant_slot_bytes: dict[tuple[int, int], float] = {
        (128, 64): 144.0,
        (128, 16): 192.0,
        (256, 64): 272.0,
        (256, 16): 320.0,
    }
    for (
        case_head_dim,
        case_page_size,
    ), expected_bytes in expected_turboquant_slot_bytes.items():
        assert roofline.turboquant_slot_bytes(
            case_head_dim, case_page_size
        ) == pytest.approx(expected_bytes)

    num_layers = 8
    batch_size = 16
    head_dim = 128
    context_low = 1024
    context_high = 17408
    delta_slots = num_layers * batch_size * (context_high - context_low)
    gqa_fp8 = make_profile(
        "gqa-fp8",
        num_layers=num_layers,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=head_dim,
        kv_dtype="fp8",
    )
    gqa_turboquant_profile = models.finalize_model_profile(
        replace(gqa_fp8, name="gqa-turboquant", kv_dtype="turboquant_4bit_nc")
    )
    tpu7x = make_chip()
    workload_short_ctx = make_workload(
        "decode", batch=batch_size, tp=8, context=context_low
    )

    turboquant_delta_gb = measure_kv_context_delta_gb(
        gqa_turboquant_profile, workload_short_ctx, context_high, tpu7x
    )
    fp8_delta_gb = measure_kv_context_delta_gb(
        gqa_fp8, workload_short_ctx, context_high, tpu7x
    )
    per_slot_turboquant_bytes = (turboquant_delta_gb * BYTES_PER_GB) / delta_slots
    expected_slot_bytes = expected_turboquant_slot_bytes[
        (head_dim, constants.TURBOQUANT_DEFAULT_PAGE_SIZE)
    ]
    # FP8 K+V stores 2 tensors * head_dim * 1 B per head-token (256 B).
    expected_fp8_slot_bytes = float(2 * head_dim * constants.DTYPE_BYTES["fp8"])
    # Two 3-decimal hbm_used_gb terms enter the difference: 10^-3 GB / delta_slots.
    slot_bytes_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / delta_slots
    assert per_slot_turboquant_bytes == pytest.approx(
        expected_slot_bytes, abs=slot_bytes_rounding_bound
    )
    assert per_slot_turboquant_bytes < expected_fp8_slot_bytes
    assert turboquant_delta_gb < fp8_delta_gb


def test_expert_weight_block_k_overrides_zero_dense_block_k() -> None:
    """Verify nonzero expert_weight_block_k activates MoE subchannel vector ops."""
    expert_weight_block_k = 16
    profile_zero_block_k = make_profile(
        "moe-subchannel-k0",
        num_layers=4,
        num_moe_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        moe_intermediate_size=1024,
        num_experts=16,
        top_k=2,
        weight_dtype="fp8",
        expert_dtype="nvfp4",
        expert_weight_block_k=0,
    )
    assert profile_zero_block_k.expert_weight_block_k == 0
    profile_expert_block_k16 = models.finalize_model_profile(
        replace(
            profile_zero_block_k,
            name="moe-subchannel-k16",
            expert_weight_block_k=expert_weight_block_k,
        )
    )
    assert profile_expert_block_k16.weight_block_k == 0
    assert profile_expert_block_k16.expert_weight_block_k == expert_weight_block_k

    vector_only_chip = make_chip("vpu")
    workload = make_workload(
        "decode", batch=16, tp=8, ep=8, context=1024, dispatch_regime="zero_floor"
    )
    per_op_zero_block_k = scope_map(
        advisor.evaluate_scopes(profile_zero_block_k, workload, vector_only_chip)
    )["per_op"]
    per_op_block_k16 = scope_map(
        advisor.evaluate_scopes(profile_expert_block_k16, workload, vector_only_chip)
    )["per_op"]
    assert per_op_block_k16.compute_us > per_op_zero_block_k.compute_us


def test_hadamard_kv_bf16_flops_and_vpu_compute_scaling() -> None:
    """Verify Hadamard KV rotation FLOPs and BF16 vector compute ordering."""
    gqa_base_profile = make_profile(
        "gqa-hadamard",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype="fp8",
    )
    hadamard_ops_fp8 = roofline.compute_hadamard_kv_bf16_flops(
        "fp8", (4, 1, 128), 16, 8
    )
    hadamard_ops_int4 = roofline.compute_hadamard_kv_bf16_flops(
        "int4_per_token_head", (4, 1, 128), 16, 8
    )
    hadamard_ops_turboquant = roofline.compute_hadamard_kv_bf16_flops(
        "turboquant_4bit_nc", (4, 1, 128), 16, 8
    )
    expected_turboquant_flops = float(2 * 128 * 128 * (4 + 1) * 16 * 8)
    expected_int4_flops = 2.0 * expected_turboquant_flops
    assert hadamard_ops_fp8 == 0.0
    assert hadamard_ops_turboquant == pytest.approx(expected_turboquant_flops)
    assert hadamard_ops_int4 == pytest.approx(expected_int4_flops)

    bf16_compute_only_chip = make_chip("mxu", fp8_flops_per_s=UNBOUNDED_RATE)
    rotation_workload = make_workload(
        "decode", batch=2048, tp=8, context=1024, dispatch_regime="zero_floor"
    )
    gqa_bf16 = models.finalize_model_profile(replace(gqa_base_profile, kv_dtype="bf16"))
    gqa_turboquant_profile = models.finalize_model_profile(
        replace(gqa_base_profile, kv_dtype="turboquant_4bit_nc")
    )
    gqa_int4 = models.finalize_model_profile(
        replace(gqa_base_profile, kv_dtype="int4_per_token_head")
    )
    bf16_us_fp8 = scope_map(
        advisor.evaluate_scopes(
            gqa_base_profile, rotation_workload, bf16_compute_only_chip
        )
    )["per_op"].compute_us
    bf16_us_bf16 = scope_map(
        advisor.evaluate_scopes(gqa_bf16, rotation_workload, bf16_compute_only_chip)
    )["per_op"].compute_us
    bf16_us_turboquant = scope_map(
        advisor.evaluate_scopes(
            gqa_turboquant_profile, rotation_workload, bf16_compute_only_chip
        )
    )["per_op"].compute_us
    bf16_us_int4 = scope_map(
        advisor.evaluate_scopes(gqa_int4, rotation_workload, bf16_compute_only_chip)
    )["per_op"].compute_us
    assert bf16_us_int4 > bf16_us_turboquant > bf16_us_bf16 > bf16_us_fp8
    # Four signed rounded terms enter: int4 - 2 * turboquant + bf16.
    bf16_diff_rounding_bound = 4.0 * ROUND_HALF_UNIT_US
    assert bf16_us_int4 - bf16_us_bf16 == pytest.approx(
        2.0 * (bf16_us_turboquant - bf16_us_bf16), abs=bf16_diff_rounding_bound
    )


def test_weight_int4_per_token_head_is_rejected() -> None:
    """Verify GQA weight_dtype int4_per_token_head fails config and input checks."""
    gqa_valid_profile = make_profile(
        "gqa-weight-int4-reject",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype="fp8",
        weight_dtype="bf16",
    )
    validation_workload = make_workload("decode", batch=16, tp=8, context=2048)
    assert vmem.validate_advise_inputs(gqa_valid_profile, validation_workload) is None
    gqa_int4_weight_profile = replace(
        gqa_valid_profile, weight_dtype="int4_per_token_head"
    )
    with pytest.raises(errors.MegakernelConfigError, match="weight_dtype"):
        models.finalize_model_profile(gqa_int4_weight_profile)
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"^Invalid parallelism, layers, or dtype$",
    ):
        vmem.validate_advise_inputs(gqa_int4_weight_profile, validation_workload)


def test_lowrank_hyper_connection_param_count_and_streams() -> None:
    """Verify low-rank HyperConnection parameter totals and stream count."""
    num_layers = 48
    hidden_size = 2560
    num_streams = 4
    lowrank_dim = 320
    lowrank_hc_base_profile = make_profile(
        "lowrank-no-hc",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=24,
        num_kv_heads=2,
        head_dim=256,
        weight_dtype="bf16",
    )
    lowrank_hc_profile = models.finalize_model_profile(
        replace(
            lowrank_hc_base_profile,
            name="lowrank-hc",
            layer_families=(),
            hyper_connection=specs.HyperConnectionSpec(
                kind="lowrank",
                num_streams=num_streams,
                lowrank_dim=lowrank_dim,
                has_final_mixer=True,
            ),
        )
    )
    # Per sublayer: dynamic up+down low-rank proj + static mixer; plus final mixer.
    per_sublayer_params = (
        2 * num_streams * hidden_size * lowrank_dim
        + num_streams * num_streams * hidden_size
    )
    final_mixer_params = 2 * num_streams * hidden_size * lowrank_dim
    expected_lowrank_hc_params = (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer_params
        + final_mixer_params
    )
    assert lowrank_hc_profile.residual_streams == num_streams
    assert "hyper_connection" in lowrank_hc_profile.layer_families
    assert (
        models.hyper_connection_total_params(lowrank_hc_profile)
        == expected_lowrank_hc_params
    )
    assert (
        roofline.compute_decoder_param_count(lowrank_hc_profile)
        - roofline.compute_decoder_param_count(lowrank_hc_base_profile)
        == expected_lowrank_hc_params
    )


def test_mhc_param_count_vmem_and_sinkhorn_compute_scaling() -> None:
    """Verify mHC param counts, residual VMEM bytes, and Sinkhorn scaling."""
    num_layers = 40
    hidden_size = 5120
    num_streams = 4
    deepseek_mhc_profile = make_profile(
        "deepseek-mhc",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=64,
        num_kv_heads=1,
        head_dim=512,
        hyper_connection=specs.HyperConnectionSpec(
            kind="mhc", num_streams=num_streams, sinkhorn_iters=20
        ),
    )
    # Per sublayer: (streams^2 + pre/post terms * streams) * (streams * hidden_size)
    # across 2 sublayers.
    mhc_per_sublayer_params = (
        num_streams * num_streams + constants.MHC_DYNAMIC_PROJ_TERMS * num_streams
    ) * (num_streams * hidden_size)
    expected_mhc_layer_params = (
        constants.SUBLAYER_BOUNDARIES_PER_LAYER * mhc_per_sublayer_params
    )
    expected_mhc_total_params = num_layers * expected_mhc_layer_params
    assert "mhc" in deepseek_mhc_profile.layer_families
    assert (
        models.hyper_connection_total_params(deepseek_mhc_profile) // num_layers
        == expected_mhc_layer_params
    )
    assert (
        models.hyper_connection_total_params(deepseek_mhc_profile)
        == expected_mhc_total_params
    )

    workload = make_workload(
        "decode", batch=32, tp=8, context=1024, dispatch_regime="zero_floor"
    )
    deepseek_mhc_iters5_profile = models.finalize_model_profile(
        replace(
            deepseek_mhc_profile,
            hyper_connection=specs.HyperConnectionSpec(
                kind="mhc", num_streams=num_streams, sinkhorn_iters=5
            ),
        )
    )
    deepseek_mhc_streams2_profile = models.finalize_model_profile(
        replace(
            deepseek_mhc_profile,
            hyper_connection=specs.HyperConnectionSpec(
                kind="mhc", num_streams=2, sinkhorn_iters=20
            ),
        )
    )
    _, _, sinkhorn_vec_ops_20_iters = roofline.compute_hyper_connection_terms(
        deepseek_mhc_profile, num_layers, 8, 32
    )
    _, _, sinkhorn_vec_ops_5_iters = roofline.compute_hyper_connection_terms(
        deepseek_mhc_iters5_profile, num_layers, 8, 32
    )
    _, _, sinkhorn_vec_ops_2_streams = roofline.compute_hyper_connection_terms(
        deepseek_mhc_streams2_profile, num_layers, 8, 32
    )
    assert sinkhorn_vec_ops_20_iters > sinkhorn_vec_ops_5_iters
    assert sinkhorn_vec_ops_20_iters > sinkhorn_vec_ops_2_streams
    assert (
        vmem.compute_per_token_vmem_bytes(deepseek_mhc_profile, workload)[
            "residual_buffer_bytes"
        ]
        > vmem.compute_per_token_vmem_bytes(deepseek_mhc_streams2_profile, workload)[
            "residual_buffer_bytes"
        ]
    )
    vector_only_chip = make_chip("vpu")
    compute_iters_20 = scope_map(
        advisor.evaluate_scopes(deepseek_mhc_profile, workload, vector_only_chip)
    )["per_op"].compute_us
    compute_iters_5 = scope_map(
        advisor.evaluate_scopes(deepseek_mhc_iters5_profile, workload, vector_only_chip)
    )["per_op"].compute_us
    assert compute_iters_20 > compute_iters_5


def test_hf_grouped_o_lora_and_mxfp4_expert_parsing() -> None:
    """Verify HF grouped o_lora_rank and MXFP4 expert parsing."""
    hidden_size = 5120
    num_attention_heads = 64
    num_kv_heads = 1
    head_dim = 512
    q_lora_rank = 1280
    o_lora_rank = 1024
    o_groups = 8
    grouped_o_lora_config: dict[str, object] = {
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "glm_moe_dsa",
            "hidden_size": hidden_size,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": 64,
            "q_lora_rank": q_lora_rank,
            "o_lora_rank": o_lora_rank,
            "o_groups": o_groups,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
        },
    }
    grouped_o_lora_profile = models.parse_hf_config_profile(
        grouped_o_lora_config, name="grouped-o-lora-primitives"
    )
    q_dim_tp1 = num_attention_heads * head_dim
    expected_tp1_attn_params = float(
        q_lora_rank * hidden_size
        + q_dim_tp1 * q_lora_rank
        + 2 * num_kv_heads * head_dim * hidden_size
        + o_lora_rank * q_dim_tp1
        + hidden_size * (o_groups * o_lora_rank)
    )
    tp_16 = 16
    q_dim_tp16 = (num_attention_heads // tp_16) * head_dim
    expected_tp16_o_lora_a_params = float(o_lora_rank * q_dim_tp16)
    expected_block_k_32 = 32
    assert grouped_o_lora_profile.o_lora_rank == o_lora_rank
    assert grouped_o_lora_profile.o_groups == o_groups
    assert grouped_o_lora_profile.expert_dtype == "mxfp4"
    assert grouped_o_lora_profile.weight_block_k == expected_block_k_32
    assert roofline.compute_attention_params(grouped_o_lora_profile, 1, 1, 1)[
        3
    ] == pytest.approx(expected_tp1_attn_params)
    tp16_with_o_lora = roofline.compute_attention_params(
        grouped_o_lora_profile, tp_16, 1, 1
    )[3]
    tp16_zero_o_lora_a = float(
        q_lora_rank * hidden_size
        + q_dim_tp16 * q_lora_rank
        + 2 * num_kv_heads * head_dim * hidden_size
        + hidden_size * ((o_groups * o_lora_rank) // tp_16)
    )
    assert tp16_with_o_lora - tp16_zero_o_lora_a == pytest.approx(
        expected_tp16_o_lora_a_params
    )


def test_hf_quant_skip_state_dtype_defaults_and_kv_dtype_aliases() -> None:
    """Verify HF quant skip parsing, state dtype defaults, and kv_dtype aliases."""
    quant_skip_modules = [
        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
        for layer_idx in range(3, 48, 4)
    ]
    hybrid_layer_types = [
        layer_token
        for _ in range(12)
        for layer_token in (
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        )
    ]
    quant_skip_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": hybrid_layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "output_gate_type": "sigmoid",
            "hc_count": 4,
            "hc_lowrank": 320,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": quant_skip_modules,
        },
    }
    quant_skip_profile = models.parse_hf_config_profile(
        quant_skip_config, name="quant-skip-primitives"
    )
    assert quant_skip_profile.weight_dtype == "bf16"
    assert quant_skip_profile.act_dtype == "bf16"
    assert quant_skip_profile.expert_dtype == "fp8"
    assert quant_skip_profile.expert_act_dtype == "fp8"
    assert quant_skip_profile.has_attn_output_gate

    assert models.default_serving_state_dtype("qwen4_exp_text") == "fp32"
    assert models.default_serving_state_dtype("kimi_linear") == "fp32"
    assert models.default_serving_state_dtype("qwen3_5_moe_text") == "bf16"

    alias_profile = models.finalize_model_profile(
        replace(quant_skip_profile, kv_dtype="bfloat16")
    )
    assert alias_profile.kv_dtype == "bf16"
    auto_profile = models.finalize_model_profile(
        replace(quant_skip_profile, kv_dtype="auto")
    )
    assert auto_profile.kv_dtype == "bf16"


def test_turboquant_rejects_unsupported_kv_page_size() -> None:
    """Verify turboquant_4bit_nc accepts page sizes 16 and 64 and rejects 32."""
    head_dim = 128
    unsupported_page_size = 32
    supported_page_16 = 16
    supported_page_64 = 64

    assert roofline.turboquant_slot_bytes(head_dim, supported_page_16) > 0.0
    assert roofline.turboquant_slot_bytes(head_dim, supported_page_64) > 0.0
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"turboquant_4bit_nc requires kv_page_size in \(16, 64\), got 32",
    ):
        roofline.turboquant_slot_bytes(head_dim, unsupported_page_size)

    profile = make_profile(
        "turboquant-page-size-test",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=head_dim,
        kv_dtype="turboquant_4bit_nc",
    )
    tpu7x = make_chip()
    unsupported_workload = make_workload(
        "decode",
        batch=8,
        tp=8,
        context=2048,
        kv_page_size=unsupported_page_size,
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"kv_dtype='turboquant_4bit_nc' requires kv_page_size in \(16, 64\)",
    ):
        advisor.evaluate_scopes(profile, unsupported_workload, tpu7x)

    for supported_page_size in (supported_page_16, supported_page_64):
        supported_workload = replace(
            unsupported_workload, kv_page_size=supported_page_size
        )
        assert advisor.evaluate_scopes(profile, supported_workload, tpu7x)


@pytest.mark.parametrize(
    ("num_kv_heads", "tp_degree", "dcp_degree", "dcp_span", "expected_heads"),
    [
        pytest.param(4, 8, 4, "tp_group", 2, id="tp_group-kv4-tp8-dcp4"),
        pytest.param(4, 8, 8, "tp_group", 4, id="tp_group-kv4-tp8-dcp8"),
        pytest.param(4, 4, 4, "tp_group", 4, id="tp_group-kv4-tp4-dcp4"),
        pytest.param(4, 8, 2, "tp_group", 1, id="tp_group-kv4-tp8-dcp2"),
        pytest.param(4, 8, 1, "tp_group", 1, id="tp_group-kv4-tp8-dcp1"),
        pytest.param(4, 16, 8, "tp_group", 2, id="tp_group-kv4-tp16-dcp8"),
        pytest.param(4, 16, 16, "tp_group", 4, id="tp_group-kv4-tp16-dcp16"),
        pytest.param(4, 4, 2, "tp_group", 2, id="tp_group-kv4-tp4-dcp2"),
        pytest.param(4, 6, 1, "tp_group", 1, id="tp_group-ceil-kv4-tp6-dcp1"),
        pytest.param(4, 6, 2, "tp_group", 2, id="tp_group-ceil-kv4-tp6-dcp2"),
        pytest.param(4, 6, 4, "tp_group", 3, id="tp_group-ceil-kv4-tp6-dcp4"),
        pytest.param(4, 8, 16, "tp_group", 4, id="tp_group-clamp-dcp16-gt-tp8"),
        pytest.param(0, 8, 4, "tp_group", 0, id="tp_group-zero-kv"),
        pytest.param(4, 8, 4, "kv_heads", 2, id="kv_heads-kv4-tp8-dcp4"),
        pytest.param(4, 8, 16, "kv_heads", 4, id="kv_heads-kv4-tp8-dcp16"),
        pytest.param(0, 8, 4, "kv_heads", 0, id="kv_heads-zero-kv"),
        pytest.param(4, 2, 1, "tp_group", 2, id="tp_group-kv4-tp2-dcp1"),
        pytest.param(4, 4, 1, "tp_group", 1, id="tp_group-kv4-tp4-dcp1"),
    ],
)
def test_wide_dcp_kv_heads_per_rank_matches_sharding_rule(
    num_kv_heads: int,
    tp_degree: int,
    dcp_degree: int,
    dcp_span: str,
    expected_heads: int,
) -> None:
    """Verify Wide-DCP KV heads per rank across standard and boundary cases.

    Rules under test:
    - tp_group: min(num_kv_heads, max(1, ceil(num_kv_heads * dcp / tp)))
    - kv_heads: max(1, ceil(num_kv_heads / max(1, tp // min(dcp, tp))))
    """
    assert (
        vmem.wide_dcp_kv_heads_per_rank(num_kv_heads, tp_degree, dcp_degree, dcp_span)
        == expected_heads
    )


@pytest.mark.parametrize(
    ("build_invalid_spec", "expected_error_pattern"),
    [
        pytest.param(
            lambda: specs.HyperConnectionSpec(
                kind=cast("constants.HyperConnectionKind", "invalid")
            ),
            r"HyperConnectionSpec\.kind must be one of",
            id="hyper_connection-kind_invalid",
        ),
        pytest.param(
            lambda: specs.HyperConnectionSpec(kind="mhc", num_streams=0),
            r"HyperConnectionSpec\.num_streams must be >= 1",
            id="hyper_connection-streams_zero",
        ),
    ],
)
def test_spec_post_init_rejects_invalid_hyper_connection_fields(
    build_invalid_spec: Callable[[], object],
    expected_error_pattern: str,
) -> None:
    """Verify HyperConnectionSpec rejects invalid kind or zero streams."""
    with pytest.raises(errors.MegakernelConfigError, match=expected_error_pattern):
        build_invalid_spec()


def test_tp_group_wide_dcp_honors_explicit_kv_split_across_pricing_and_vmem() -> None:
    """Honor explicit kv_split > dcp across VMEM and GQA KV slope pricing."""
    chip_spec = make_chip()
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    hidden_size = 512
    tensor_parallel = 8
    kv_split_degree = 4

    wide_dcp_profile = make_profile(
        "wide-dcp-explicit-kv-split",
        num_layers=16,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        weight_dtype="fp8",
        kv_dtype="fp8",
        dcp_span="tp_group",
    )
    kv_split_workload = make_workload(
        "decode",
        batch=4,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    matching_dcp_workload = make_workload(
        "decode",
        batch=4,
        tp=tensor_parallel,
        dcp=kv_split_degree,
        kv_split=1,
        dispatch_regime="zero_floor",
    )
    kv_split_vmem = vmem.compute_per_token_vmem_bytes(
        wide_dcp_profile, kv_split_workload
    )
    matching_dcp_vmem = vmem.compute_per_token_vmem_bytes(
        wide_dcp_profile, matching_dcp_workload
    )
    local_attention_heads = attention_heads // tensor_parallel
    expected_local_kv_heads = min(
        kv_heads, math.ceil(kv_heads * kv_split_degree / tensor_parallel)
    )
    expected_attn_scratch = (
        2 * (2 * local_attention_heads + 2 * expected_local_kv_heads) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    assert kv_split_vmem["attn_scratch_bytes"] == expected_attn_scratch
    assert (
        kv_split_vmem["attn_scratch_bytes"] == matching_dcp_vmem["attn_scratch_bytes"]
    )

    low_context = 4096
    high_context = 65536
    low_context_workload = make_workload(
        "decode",
        batch=1,
        isl=low_context,
        context=low_context,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    high_context_workload = replace(
        low_context_workload, isl=high_context, context=high_context
    )
    low_context_scopes = scope_map(
        advisor.evaluate_scopes(wide_dcp_profile, low_context_workload, chip_spec)
    )
    high_context_scopes = scope_map(
        advisor.evaluate_scopes(wide_dcp_profile, high_context_workload, chip_spec)
    )
    num_wide_layers = wide_dcp_profile.num_layers
    kv_tensors_per_head = 2
    kv_bytes_per_token_all_layers = (
        num_wide_layers
        * (
            kv_tensors_per_head
            * expected_local_kv_heads
            * head_dimension
            * float(constants.DTYPE_BYTES["fp8"])
        )
        / kv_split_degree
    )
    expected_hbm_delta_us = (
        (high_context - low_context)
        * kv_bytes_per_token_all_layers
        / chip_spec.hbm_bw_bytes_per_s
    ) * 1e6
    observed_hbm_delta_us = (
        high_context_scopes["per_op"].hbm_us - low_context_scopes["per_op"].hbm_us
    )
    # Two rounded hbm_us terms enter the difference vs unrounded expected_hbm_delta_us.
    hbm_delta_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert observed_hbm_delta_us == pytest.approx(
        expected_hbm_delta_us, abs=hbm_delta_rounding_bound
    )


def test_unfinalized_hyper_connection_uses_effective_residual_streams() -> None:
    """Use hyper_connection.num_streams on unfinalized profiles across scopes."""
    hbm_chip = make_chip("hbm")
    num_layers = 4
    hidden_size = 1024
    num_attention_heads = 8
    num_kv_heads = 4
    head_dimension = 128
    num_streams = 4
    lowrank_dim = 64
    context_length = 64

    unfinalized_profile = make_profile(
        "unfinalized-hc-streams",
        finalize=False,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dimension,
        num_attention_layers=num_layers,
        num_moe_layers=0,
        weight_dtype="bf16",
        kv_dtype="fp8",
        residual_streams=1,
        hyper_connection=specs.HyperConnectionSpec(
            kind="lowrank", num_streams=num_streams, lowrank_dim=lowrank_dim
        ),
    )
    finalized_profile = models.finalize_model_profile(unfinalized_profile)
    assert unfinalized_profile.residual_streams == 1
    assert finalized_profile.residual_streams == num_streams

    hc_per_sublayer_params = (
        2 * num_streams * hidden_size * lowrank_dim
        + num_streams * num_streams * hidden_size
    )
    hc_params = (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * hc_per_sublayer_params
    )
    attention_params = (
        num_layers
        * hidden_size
        * 2
        * (num_attention_heads * head_dimension + num_kv_heads * head_dimension)
    )
    weight_bytes = (attention_params + hc_params) * float(constants.BF16_BYTES)
    # Two rounded microsecond terms enter: advisor hbm_us and rounded expected hbm_us.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    bytes_per_mb = 1e6

    for batch_size, expect_tiled_whole_step in ((16, False), (2048, True)):
        decode_workload = make_workload(
            "decode",
            batch=batch_size,
            tp=1,
            context=context_length,
            dispatch_regime="zero_floor",
        )
        unfinalized_scopes = scope_map(
            advisor.evaluate_scopes(unfinalized_profile, decode_workload, hbm_chip)
        )
        finalized_scopes = scope_map(
            advisor.evaluate_scopes(finalized_profile, decode_workload, hbm_chip)
        )
        assert (
            unfinalized_scopes["whole_step"].num_vmem_splits > 1
        ) is expect_tiled_whole_step

        kv_read_bytes = (
            num_layers
            * batch_size
            * context_length
            * (2 * num_kv_heads * head_dimension * float(constants.DTYPE_BYTES["fp8"]))
        )
        token_residual_bytes = batch_size * hidden_size * float(constants.BF16_BYTES)
        # per_op: 4x/layer; single_layer & tiled whole_step: 2x/layer; untiled: 2x.
        expected_activation_bytes = {
            "per_op": 4.0 * num_streams * num_layers * token_residual_bytes,
            "single_layer": 2.0 * num_layers * token_residual_bytes * num_streams,
            "whole_step": (
                2.0 * num_streams * num_layers * token_residual_bytes
                if expect_tiled_whole_step
                else 2.0 * token_residual_bytes * num_streams
            ),
        }
        for scope_name, scope_act_bytes in expected_activation_bytes.items():
            assert (
                unfinalized_scopes[scope_name].act_hbm_mb
                == finalized_scopes[scope_name].act_hbm_mb
            )
            assert (
                unfinalized_scopes[scope_name].hbm_us
                == finalized_scopes[scope_name].hbm_us
            )
            assert unfinalized_scopes[scope_name].act_hbm_mb == pytest.approx(
                scope_act_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_ACT_MB
            )
            expected_hbm_us = round(
                (
                    (weight_bytes + kv_read_bytes + scope_act_bytes)
                    / hbm_chip.hbm_bw_bytes_per_s
                )
                * 1e6,
                2,
            )
            assert unfinalized_scopes[scope_name].hbm_us == pytest.approx(
                expected_hbm_us, abs=us_rounding_bound
            )
        if expect_tiled_whole_step:
            whole_step_vmem_splits = unfinalized_scopes["whole_step"].num_vmem_splits
            expected_saved_activation_bytes = (
                4.0 * num_streams * num_layers * token_residual_bytes
                - expected_activation_bytes["whole_step"]
            )
            # ScopeEstimate.critical_weight_gb rounds to 4 decimal places.
            critical_weight_decimals = 4
            expected_critical_weight_gb = round(
                (expected_saved_activation_bytes / (whole_step_vmem_splits - 1))
                / BYTES_PER_GB,
                critical_weight_decimals,
            )
            # Two rounded 4-decimal critical_weight_gb values enter.
            critical_weight_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
            assert (
                unfinalized_scopes["whole_step"].critical_weight_gb
                == finalized_scopes["whole_step"].critical_weight_gb
            )
            assert unfinalized_scopes["whole_step"].critical_weight_gb == pytest.approx(
                expected_critical_weight_gb, abs=critical_weight_rounding_bound
            )


def test_compute_attention_params_honors_dcp_for_kv_heads_span() -> None:
    """Honor dcp > kv_split in compute_attention_params when dcp_span is kv_heads."""
    hidden_size = 1024
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    tensor_parallel = 8
    kv_split_degree = 1
    dcp_degree = 4

    kv_heads_profile = make_profile(
        "kv-heads-span-dcp-test",
        num_layers=4,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        dcp_span="kv_heads",
    )
    local_attn_heads, local_kv_heads, q_dim, attention_params = (
        roofline.compute_attention_params(
            kv_heads_profile, tensor_parallel, kv_split_degree, dcp_degree
        )
    )
    expected_local_attn_heads = math.ceil(attention_heads / tensor_parallel)
    effective_seq_split = max(1, kv_split_degree, dcp_degree)
    kv_split_tp = min(effective_seq_split, tensor_parallel)
    expected_local_kv_heads = math.ceil(
        kv_heads / max(1, tensor_parallel // kv_split_tp)
    )
    expected_attention_params = float(
        hidden_size
        * 2
        * (
            expected_local_attn_heads * head_dimension
            + expected_local_kv_heads * head_dimension
        )
    )
    assert local_attn_heads == expected_local_attn_heads
    assert local_kv_heads == expected_local_kv_heads
    assert q_dim == expected_local_attn_heads * head_dimension
    assert attention_params == expected_attention_params

    zero_kv_profile = replace(kv_heads_profile, num_kv_heads=0)
    _, zero_local_kv_heads, _, _ = roofline.compute_attention_params(
        zero_kv_profile, tensor_parallel, kv_split_degree, dcp_degree
    )
    assert zero_local_kv_heads == 0


def test_dense_mixed_phase_dcp_sensitivity_matches_decode_and_hops() -> None:
    """Match mixed-phase DCP sensitivity and sync-boundary count to decode phase."""
    tpu7x_chip = make_chip()
    num_layers = 4
    tensor_parallel = 8
    dcp_degree = 4
    dcp_hops = round(math.log2(dcp_degree))

    dense_ar_profile = make_profile(
        "dense-mixed-dcp-sensitivity-ar",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        weight_dtype="bf16",
        kv_dtype="fp8",
        ar_slots_per_layer=2,
    )
    dense_no_ar_profile = replace(
        dense_ar_profile,
        name="dense-mixed-dcp-sensitivity-no-ar",
        ar_slots_per_layer=0,
    )

    def _sensitivity_map(
        profile: models.ModelProfile, phase: advisor.Phase, dcp: int
    ) -> dict[str, float]:
        """Return unresolved assumption sensitivities keyed by assumption name."""
        workload = (
            make_workload(
                "decode",
                batch=2,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                context=128,
                dispatch_regime="zero_floor",
            )
            if phase == "decode"
            else make_workload(
                "mixed",
                batch=1,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                chunk_size=1,
                context=128,
                dispatch_regime="zero_floor",
            )
        )
        rep = advisor.advise(profile, workload, tpu7x_chip)
        return {
            str(entry["name"]): float(str(entry["sensitivity_us"]))
            for entry in rep.unresolved_assumptions
        }

    lat_lo_us, lat_hi_us = tpu7x_chip.collective_latency_us_bracket
    expected_dcp_hops = num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * dcp_hops
    expected_collective_lat_delta_us = round(
        expected_dcp_hops * (lat_hi_us - lat_lo_us), 2
    )
    expected_call_factor_delta_us = round(
        (constants.PER_OP_COLLECTIVE_CALL_FACTOR - 1.0) * expected_dcp_hops * lat_hi_us,
        2,
    )
    # Three rounded terms enter: mixed dcp4, mixed dcp1, and expected delta.
    expected_delta_rounding_bound = 3.0 * ROUND_HALF_UNIT_US
    # Four rounded terms enter: mixed (dcp4, dcp1) and decode (dcp4, dcp1).
    phase_delta_rounding_bound = 4.0 * ROUND_HALF_UNIT_US

    ar_decode_dcp1 = _sensitivity_map(dense_ar_profile, "decode", 1)
    ar_decode_dcp4 = _sensitivity_map(dense_ar_profile, "decode", dcp_degree)
    ar_mixed_dcp1 = _sensitivity_map(dense_ar_profile, "mixed", 1)
    ar_mixed_dcp4 = _sensitivity_map(dense_ar_profile, "mixed", dcp_degree)

    decode_lat_delta = (
        ar_decode_dcp4["collective_latency_us"]
        - ar_decode_dcp1["collective_latency_us"]
    )
    mixed_lat_delta = (
        ar_mixed_dcp4["collective_latency_us"] - ar_mixed_dcp1["collective_latency_us"]
    )
    assert mixed_lat_delta > 0.0
    assert mixed_lat_delta == pytest.approx(
        decode_lat_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_lat_delta == pytest.approx(
        expected_collective_lat_delta_us, abs=expected_delta_rounding_bound
    )

    decode_factor_delta = (
        ar_decode_dcp4["per_op_collective_call_factor"]
        - ar_decode_dcp1["per_op_collective_call_factor"]
    )
    mixed_factor_delta = (
        ar_mixed_dcp4["per_op_collective_call_factor"]
        - ar_mixed_dcp1["per_op_collective_call_factor"]
    )
    assert mixed_factor_delta > 0.0
    assert mixed_factor_delta == pytest.approx(
        decode_factor_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_factor_delta == pytest.approx(
        expected_call_factor_delta_us, abs=expected_delta_rounding_bound
    )

    # Without TP all-reduces, only DCP triggers boundary syncs: single_layer (4 ops,
    # 3 boundaries) minus whole_step (3 ops, 2 boundaries) gives 1 boundary delta.
    boundary_delta = (num_layers - 1) - (3 - 1)
    collective_latency_us = tpu7x_chip.collective_latency_s * 1e6
    expected_boundary_delta_us = round(
        boundary_delta * constants.BOUNDARY_SYNC_HOP_FACTOR * collective_latency_us, 2
    )
    no_ar_decode_dcp1 = _sensitivity_map(dense_no_ar_profile, "decode", 1)
    no_ar_decode_dcp4 = _sensitivity_map(dense_no_ar_profile, "decode", dcp_degree)
    no_ar_mixed_dcp1 = _sensitivity_map(dense_no_ar_profile, "mixed", 1)
    no_ar_mixed_dcp4 = _sensitivity_map(dense_no_ar_profile, "mixed", dcp_degree)

    decode_boundary_delta = (
        no_ar_decode_dcp4["boundary_sync_hop_factor"]
        - no_ar_decode_dcp1["boundary_sync_hop_factor"]
    )
    mixed_boundary_delta = (
        no_ar_mixed_dcp4["boundary_sync_hop_factor"]
        - no_ar_mixed_dcp1["boundary_sync_hop_factor"]
    )
    assert mixed_boundary_delta > 0.0
    assert mixed_boundary_delta == pytest.approx(
        decode_boundary_delta, abs=phase_delta_rounding_bound
    )
    assert mixed_boundary_delta == pytest.approx(
        expected_boundary_delta_us, abs=expected_delta_rounding_bound
    )


def test_dense_mixed_phase_dcp_comm_pricing() -> None:
    """Price dense mixed-phase DCP gather communication identically to decode phase."""
    tpu7x_chip = make_chip()
    num_layers = 4
    hidden_size = 1024
    attention_heads = 16
    kv_heads = 4
    head_dimension = 128
    tensor_parallel = 8
    dcp_degree = 4

    dense_profile = make_profile(
        "dense-mixed-dcp-comm-pricing",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        weight_dtype="bf16",
        kv_dtype="fp8",
    )

    def _per_op_comm_us(phase: advisor.Phase, dcp: int) -> float:
        """Return per_op communication latency in microseconds for a phase and DCP."""
        workload = (
            make_workload(
                "decode",
                batch=2,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                context=128,
                dispatch_regime="zero_floor",
            )
            if phase == "decode"
            else make_workload(
                "mixed",
                batch=1,
                tp=tensor_parallel,
                dcp=dcp,
                isl=1,
                chunk_size=1,
                context=128,
                dispatch_regime="zero_floor",
            )
        )
        return scope_map(advisor.evaluate_scopes(dense_profile, workload, tpu7x_chip))[
            "per_op"
        ].comm_us

    decode_dcp_comm_delta_us = _per_op_comm_us("decode", dcp_degree) - _per_op_comm_us(
        "decode", 1
    )
    mixed_dcp_comm_delta_us = _per_op_comm_us("mixed", dcp_degree) - _per_op_comm_us(
        "mixed", 1
    )
    active_tokens = 2
    local_attention_heads = math.ceil(attention_heads / tensor_parallel)
    bytes_per_head_token = float(constants.BF16_BYTES) * head_dimension + float(
        constants.FP32_BYTES
    ) * (head_dimension + constants.LSE_SCALARS_PER_HEAD)
    dcp_wire_bytes = (
        num_layers
        * (dcp_degree - 1)
        * active_tokens
        * local_attention_heads
        * bytes_per_head_token
    )
    dcp_hops = round(math.log2(dcp_degree))
    # Floor comm_us prices one collective call per boundary (per_op_call_factor=1).
    dcp_calls = num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * dcp_hops
    expected_dcp_comm_delta_us = (
        dcp_wire_bytes / tpu7x_chip.ici_egress_bw_bytes_per_s
        + dcp_calls * tpu7x_chip.collective_latency_s
    ) * 1e6
    # Two rounded comm_us values enter the difference vs unrounded expected delta.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert mixed_dcp_comm_delta_us > 0.0
    assert mixed_dcp_comm_delta_us == pytest.approx(
        decode_dcp_comm_delta_us, abs=us_rounding_bound
    )
    assert mixed_dcp_comm_delta_us == pytest.approx(
        expected_dcp_comm_delta_us, abs=us_rounding_bound
    )


def test_expert_block_k_resolves_mxfp4_with_dense_block_size() -> None:
    """Verify expert_weight_block_k triggers mxfp4 pricing even with dense block_k."""
    num_layers = 8
    hidden_size = 2048
    moe_inter = 2048
    num_experts = 16
    dense_block_k = 128
    config_mapping = make_hf_config(
        "moe",
        num_layers=num_layers,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        num_experts=num_experts,
    )
    config_mapping["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [dense_block_k, dense_block_k],
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "expert_weight_block_k": constants.MXFP4_BLOCK_K,
    }
    parsed_profile = models.parse_hf_config_profile(
        config_mapping, name="dense-128-mxfp4-32"
    )
    assert parsed_profile.weight_block_k == dense_block_k
    assert parsed_profile.expert_weight_block_k == constants.MXFP4_BLOCK_K
    assert parsed_profile.expert_dtype == "mxfp4"

    tpu7x_chip = make_chip()
    decode_workload = make_workload("decode", batch=1, tp=1, ep=1, context=1024)
    fp4_profile = models.finalize_model_profile(
        replace(parsed_profile, expert_dtype="fp4")
    )
    mxfp4_report = advisor.advise(parsed_profile, decode_workload, tpu7x_chip)
    fp4_report = advisor.advise(fp4_profile, decode_workload, tpu7x_chip)
    # Routed experts hold gate, up, and down projections of [hidden, moe_inter].
    routed_projections = 3
    routed_expert_params = (
        num_layers * num_experts * routed_projections * hidden_size * moe_inter
    )
    dtype_byte_diff = constants.DTYPE_BYTES["fp4"] - constants.DTYPE_BYTES["mxfp4"]
    expected_hbm_delta_gb = (routed_expert_params * dtype_byte_diff) / BYTES_PER_GB
    hbm_round_tol_gb = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    assert fp4_report.hbm_used_gb - mxfp4_report.hbm_used_gb == pytest.approx(
        expected_hbm_delta_gb, abs=hbm_round_tol_gb
    )


def test_act_and_expert_dtype_overrides_clear_expert_act_dtype() -> None:
    """Verify act_dtype and unquantized expert overrides clear expert_act_dtype.

    Quantized expert_dtype overrides preserve expert_act_dtype.
    """
    num_layers = 4
    hidden_size = 2048
    moe_inter = 2048
    top_k = 2
    config_mapping = make_hf_config(
        "moe",
        num_layers=num_layers,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        num_experts=2,
    )
    config_mapping["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "modules_to_not_convert": ["model.layers.*.self_attn.q_proj"],
    }
    base_profile = models.parse_hf_config_profile(config_mapping, name="dyn-moe-fp8")
    assert base_profile.expert_act_dtype == "fp8"

    fp8_act_base = replace(base_profile, act_dtype="fp8", kv_dtype="bf16")
    act_overridden = models.resolve_model_profile(fp8_act_base, act_dtype="bf16")
    assert act_overridden.act_dtype == "bf16"
    assert act_overridden.expert_act_dtype == ""

    tpu7x_chip = make_chip()
    compute_chip = make_chip("mxu")
    prefill_isl = 1024
    workload = make_workload(
        "prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        ep=1,
        dispatch_regime="zero_floor",
    )
    base_compute_us = scope_map(
        advisor.evaluate_scopes(fp8_act_base, workload, compute_chip)
    )["per_op"].compute_us
    act_compute_us = scope_map(
        advisor.evaluate_scopes(act_overridden, workload, compute_chip)
    )["per_op"].compute_us
    routed_projections = 3
    flops_moe = (
        2.0
        * prefill_isl
        * num_layers
        * top_k
        * (routed_projections * hidden_size * moe_inter)
    )
    expected_delta_us = (
        flops_moe
        * (1.0 / tpu7x_chip.bf16_flops_per_s - 1.0 / tpu7x_chip.fp8_flops_per_s)
        * 1e6
    )
    assert act_compute_us - base_compute_us == pytest.approx(
        expected_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    base_compute_us = scope_map(
        roofline.evaluate_scopes(base_profile, specs.WorkloadSpec(), "tpu7x")
    )["per_op"].compute_us

    expert_overridden = models.resolve_model_profile(base_profile, expert_dtype="bf16")
    assert expert_overridden.expert_dtype == "bf16"
    assert expert_overridden.expert_act_dtype == ""

    expert_mxfp4 = models.resolve_model_profile(base_profile, expert_dtype="mxfp4")
    assert expert_mxfp4.expert_dtype == "mxfp4"
    assert expert_mxfp4.expert_act_dtype == "fp8"

    expert_same = models.resolve_model_profile(base_profile, expert_dtype="fp8")
    assert expert_same.expert_dtype == "fp8"
    assert expert_same.expert_act_dtype == "fp8"
    assert (
        scope_map(roofline.evaluate_scopes(expert_same, specs.WorkloadSpec(), "tpu7x"))[
            "per_op"
        ].compute_us
        == base_compute_us
    )

    shared_quant_base = replace(base_profile, weight_dtype="fp8")
    cascaded_bf16 = models.resolve_model_profile(shared_quant_base, weight_dtype="bf16")
    assert cascaded_bf16.expert_dtype == "bf16"
    assert cascaded_bf16.expert_act_dtype == ""

    kv_overridden = models.resolve_model_profile(base_profile, kv_dtype="bf16")
    assert kv_overridden.expert_act_dtype == "fp8"


NON_KV_DTYPE_SETTERS: dict[
    str, Callable[[models.ModelProfile, str], models.ModelProfile]
] = {
    "weight_dtype": lambda profile, dtype: replace(profile, weight_dtype=dtype),
    "expert_dtype": lambda profile, dtype: replace(profile, expert_dtype=dtype),
    "act_dtype": lambda profile, dtype: replace(profile, act_dtype=dtype),
    "expert_act_dtype": lambda profile, dtype: replace(profile, expert_act_dtype=dtype),
    "state_dtype": lambda profile, dtype: replace(profile, state_dtype=dtype),
}
NON_KV_DTYPE_FIELDS = tuple(NON_KV_DTYPE_SETTERS)


@pytest.mark.parametrize("kv_only_dtype", sorted(constants.KV_ONLY_DTYPES))
def test_kv_only_dtypes_allowed_on_kv_dtype(kv_only_dtype: str) -> None:
    """Allow KV-only dtypes when assigned to `ModelProfile.kv_dtype`."""
    base_profile = make_profile(
        "kv-only-dtype-validation",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
    )
    allowed_profile = models.finalize_model_profile(
        replace(base_profile, kv_dtype=kv_only_dtype)
    )
    assert allowed_profile.kv_dtype == kv_only_dtype


@pytest.mark.parametrize(
    ("kv_only_dtype", "field_name"),
    [
        pytest.param(kv_only_dtype, field_name, id=f"{kv_only_dtype}-{field_name}")
        for kv_only_dtype in sorted(constants.KV_ONLY_DTYPES)
        for field_name in NON_KV_DTYPE_FIELDS
    ],
)
def test_kv_only_dtypes_rejected_for_non_kv_fields_naming_field(
    kv_only_dtype: str,
    field_name: str,
) -> None:
    """Verify KV-only dtypes fail validation on every non-KV field naming the field."""
    base_profile = make_profile(
        "kv-only-dtype-validation",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
    )
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(field_name)):
        models.finalize_model_profile(
            NON_KV_DTYPE_SETTERS[field_name](base_profile, kv_only_dtype)
        )


@pytest.mark.parametrize(
    ("kv_only_dtype", "override_field"),
    [
        pytest.param(
            kv_only_dtype, override_field, id=f"{kv_only_dtype}-{override_field}"
        )
        for kv_only_dtype in sorted(constants.KV_ONLY_DTYPES)
        for override_field in ("act_dtype", "state_dtype")
    ],
)
def test_kv_only_dtypes_rejected_for_resolve_model_overrides(
    kv_only_dtype: str,
    override_field: str,
) -> None:
    """Verify KV-only dtypes fail resolve_model_profile non-KV override checks."""
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(override_field)):
        models.resolve_model_profile("qwen3.5-397b", **{override_field: kv_only_dtype})


@pytest.mark.parametrize(
    ("expected_field", "override_entry"),
    [
        pytest.param("hyper_connection", {"hyper_connection": "lowrank"}, id="hc-str"),
        pytest.param("kind", {"hyper_connection": {}}, id="hc-missing_kind"),
    ],
)
def test_preset_parsers_reject_invalid_hyper_connection(
    expected_field: str,
    override_entry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify preset hyper_connection parser fails with MegakernelConfigError."""
    base_preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dtype_basis": "config",
    }
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    payload = {
        "presets": {"bad-preset": {**base_preset_entry, **override_entry}},
        "aliases": {},
    }
    (tmp_path / "models.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


def _build_scalar_int_hf_config(
    field_name: str, field_value: object
) -> dict[str, object]:
    """Build an HF config mapping exercising one scalar integer parser field."""
    config_mapping = make_hf_config("moe")
    if field_name in ("expert_weight_block_k", "weight_block_k", "block_k"):
        config_mapping["quantization_config"] = {
            "quant_method": "fp8",
            field_name: field_value,
        }
        return config_mapping
    if field_name in ("text_weight_block_k", "text_expert_weight_block_k"):
        cast("dict[str, object]", config_mapping["text_config"])[
            field_name.removeprefix("text_")
        ] = field_value
        return config_mapping
    context_by_field: dict[str, dict[str, object]] = {
        "hc_count": {"hc_lowrank": 64},
        "hc_lowrank": {"hc_count": 4},
        "hc_mult": {"hc_sinkhorn_iters": 10},
        "hc_sinkhorn_iters": {"hc_mult": 4},
    }
    text_config = cast("dict[str, object]", config_mapping["text_config"])
    text_config.update(context_by_field[field_name])
    text_config[field_name] = field_value
    return config_mapping


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        *[
            pytest.param(field_name, bad_value, id=f"{field_name}-{bad_id}")
            for field_name in (
                "expert_weight_block_k",
                "weight_block_k",
                "block_k",
                "text_weight_block_k",
                "hc_count",
                "hc_lowrank",
                "hc_mult",
                "hc_sinkhorn_iters",
            )
            for bad_id, bad_value in (("true", True), ("float", 1.5), ("neg1", -1))
        ],
        pytest.param("hc_count", 0, id="hc_count-zero"),
        pytest.param("hc_mult", 0, id="hc_mult-zero"),
        pytest.param(
            "text_expert_weight_block_k", True, id="text_expert_weight_block_k-true"
        ),
    ],
)
def test_new_hf_scalar_int_fields_reject_bools_floats_and_below_bound_values(
    field_name: str, invalid_value: object
) -> None:
    """Verify new HF scalar int fields reject bools, floats, and out-of-range ints."""
    config_mapping = _build_scalar_int_hf_config(field_name, invalid_value)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=re.escape(field_name.removeprefix("text_")),
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-scalar-int")


def _assert_zero_scalar_profile(field_name: str, profile: models.ModelProfile) -> None:
    """Assert expected zero-preservation invariants for one HF scalar field."""
    if field_name in {
        "expert_weight_block_k",
        "weight_block_k",
        "block_k",
        "text_weight_block_k",
    }:
        expected_expert_block_k = 0 if field_name == "expert_weight_block_k" else None
        assert profile.expert_weight_block_k == expected_expert_block_k
        assert profile.weight_block_k == 0
    elif field_name in {"hc_lowrank", "hc_sinkhorn_iters"}:
        assert profile.hyper_connection is None
    else:
        msg = f"Unexpected zero-allowed field: {field_name!r}"
        raise ValueError(msg)


@pytest.mark.parametrize(
    "field_name",
    [
        "expert_weight_block_k",
        "weight_block_k",
        "block_k",
        "text_weight_block_k",
        "hc_lowrank",
        "hc_sinkhorn_iters",
    ],
)
def test_new_hf_scalar_int_zero_allowed_fields_preserve_zero(
    field_name: str,
) -> None:
    """Verify explicit zero is accepted for zero-allowed HF scalar int fields."""
    profile = models.parse_hf_config_profile(
        _build_scalar_int_hf_config(field_name, 0),
        name=f"zero-{field_name}",
    )
    _assert_zero_scalar_profile(field_name, profile)


def test_hf_moe_layer_freq_accepts_booleans_and_rejects_malformed_entries() -> None:
    """Verify moe_layer_freq counts boolean entries."""
    valid_bool_config = make_hf_config("moe", num_layers=4)
    cast("dict[str, object]", valid_bool_config["text_config"])["moe_layer_freq"] = [
        False,
        True,
        True,
        True,
    ]
    parsed_profile = models.parse_hf_config_profile(
        valid_bool_config, name="moe-bool-freq"
    )
    expected_moe_layers = 3
    assert parsed_profile.num_moe_layers == expected_moe_layers


@pytest.mark.parametrize(
    "bad_moe_freq",
    [
        pytest.param([0, "bad", 1, 1], id="str"),
        pytest.param([0, 1.5, 1, 1], id="float"),
        pytest.param([0, -1, 1, 1], id="neg1"),
        pytest.param([0, None, 1, 1], id="none"),
    ],
)
def test_hf_moe_layer_freq_rejects_malformed_entries(
    bad_moe_freq: list[object],
) -> None:
    """Reject non-bool, float, negative, and None entries in HF moe_layer_freq."""
    bad_config = make_hf_config("moe", num_layers=4)
    cast("dict[str, object]", bad_config["text_config"])["moe_layer_freq"] = (
        bad_moe_freq
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="moe_layer_freq"):
        models.parse_hf_config_profile(bad_config, name="bad-moe-freq")


def test_identity_act_override_preserves_expert_act() -> None:
    """Verify identity act override preserves expert_act_dtype."""
    hybrid_moe = make_profile(
        "hybrid-moe",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        num_experts=64,
        top_k=4,
        moe_intermediate_size=1024,
        num_moe_layers=8,
        weight_dtype="bf16",
        expert_dtype="fp8",
        act_dtype="bf16",
        expert_act_dtype="fp8",
        kv_dtype="fp8",
    )
    identity_only = models.resolve_model_profile(hybrid_moe, act_dtype="bf16")
    assert identity_only.expert_act_dtype == "fp8"
    identity_with_kv = models.resolve_model_profile(
        hybrid_moe, act_dtype="bf16", kv_dtype="int8"
    )
    assert identity_with_kv.expert_act_dtype == "fp8"


def test_mixed_pcp_dcp_uses_decode_tokens_for_gather() -> None:
    """Verify mixed PCP+DCP gather prices decode_tokens with tight wire check."""
    num_layers = 8
    num_heads = 32
    head_dim = 128
    dcp_degree = 2
    tp_degree = 4
    decode_tokens = 4
    us_per_s = 1e6
    wire_eps_us = 1e-4
    dense_gqa = make_profile(
        "dense-gqa-mixed",
        num_layers=num_layers,
        hidden_size=4096,
        num_attention_heads=num_heads,
        num_kv_heads=8,
        head_dim=head_dim,
        intermediate_size=14336,
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="fp8",
    )
    chip = make_chip()
    dcp1_wl = make_workload(
        phase="mixed",
        batch=decode_tokens,
        isl=4096,
        chunk_size=1024,
        tp=tp_degree,
        ep=1,
        dp=1,
        pp=1,
        kv_split=2,
        dcp=1,
        pcp=2,
    )
    dcp2_wl = replace(dcp1_wl, dcp=dcp_degree)
    per_op_dcp1 = scope_map(advisor.evaluate_scopes(dense_gqa, dcp1_wl, chip))["per_op"]
    per_op_dcp2 = scope_map(advisor.evaluate_scopes(dense_gqa, dcp2_wl, chip))["per_op"]

    nh_local = num_heads // tp_degree
    bytes_per_head_tok = float(constants.BF16_BYTES) * head_dim + float(
        constants.FP32_BYTES
    ) * (head_dim + constants.LSE_SCALARS_PER_HEAD)
    expected_wire_bytes = (
        num_layers * (dcp_degree - 1) * decode_tokens * nh_local * bytes_per_head_tok
    )
    expected_calls = num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER
    expected_wire_us = expected_wire_bytes / chip.ici_egress_bw_bytes_per_s * us_per_s
    expected_latency_us = expected_calls * chip.collective_latency_s * us_per_s
    observed_delta_us = per_op_dcp2.comm_us - per_op_dcp1.comm_us
    assert observed_delta_us - expected_latency_us == pytest.approx(
        expected_wire_us, abs=2.0 * ROUND_HALF_UNIT_US + wire_eps_us
    )


def test_mxfp8_block_size_ignored_layers_and_attention_output_gate() -> None:
    """Verify MXFP8 [1,32] block size, NVFP4 experts, ignored_layers, output gate."""
    mxfp8_cfg = make_hf_config("moe", num_layers=8, hidden_size=2048, num_experts=16)
    mxfp8_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
    }
    mxfp8_profile = models.parse_hf_config_profile(mxfp8_cfg, name="mxfp8-only")
    assert mxfp8_profile.weight_dtype == "fp8"
    assert mxfp8_profile.weight_block_k == constants.MXFP8_BLOCK_K
    assert mxfp8_profile.expert_dtype == "fp8"
    assert mxfp8_profile.expert_weight_block_k is None

    hybrid_mxfp8_cfg = make_hf_config(
        "moe", num_layers=8, hidden_size=2048, num_experts=16
    )
    hybrid_mxfp8_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "moe_quant_algo": "nvfp4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "expert_dtype": "nvfp4",
        "group_size": 16,
    }
    hybrid_profile = models.parse_hf_config_profile(
        hybrid_mxfp8_cfg, name="mxfp8-nvfp4"
    )
    assert hybrid_profile.weight_dtype == "fp8"
    assert hybrid_profile.weight_block_k == constants.MXFP8_BLOCK_K
    assert hybrid_profile.expert_dtype == "nvfp4"
    assert hybrid_profile.expert_weight_block_k == constants.NVFP4_BLOCK_K

    ignored_cfg = make_hf_config("moe", num_layers=4, hidden_size=2048, num_experts=8)
    ignored_cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "ignored_layers": ["model.layers.*.self_attn.*"],
        "config_groups": {
            "group_0": {"weights": {"num_bits": 4, "group_size": 32}},
        },
    }
    ignored_profile = models.parse_hf_config_profile(ignored_cfg, name="ignored-attn")
    assert ignored_profile.weight_dtype == "bf16"
    assert ignored_profile.weight_block_k == 0
    assert ignored_profile.expert_dtype == "mxfp4"
    expected_mxfp4_block_k = 32
    assert ignored_profile.expert_weight_block_k == expected_mxfp4_block_k

    gated_cfg = make_hf_config("dense")
    cast("dict[str, object]", gated_cfg["text_config"])["attention_output_gate"] = True
    assert models.parse_hf_config_profile(gated_cfg, name="gated").has_attn_output_gate

    bad_gated_cfg = make_hf_config("dense")
    cast("dict[str, object]", bad_gated_cfg["text_config"])["attention_output_gate"] = (
        "yes"
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match="attention_output_gate"
    ):
        models.parse_hf_config_profile(bad_gated_cfg, name="bad-gated")


@pytest.mark.parametrize(
    "quant_kv_dtype",
    ["turboquant_4bit_nc", "int4_per_token_head"],
)
def test_tp_group_hadamard_flops_invariant_across_dcp(quant_kv_dtype: str) -> None:
    """Verify tp_group Hadamard KV rotation FLOPs do not inflate under dcp > 1."""
    base_profile = make_profile(
        "tp-group-hadamard",
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        dcp_span="tp_group",
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="bf16",
    )
    quant_profile = replace(base_profile, kv_dtype=quant_kv_dtype)
    chip = make_chip("mxu")
    deltas_us: list[float] = []
    for dcp_degree in (1, 4):
        wl = make_workload(
            phase="decode",
            batch=512,
            isl=4096,
            context=8192,
            tp=8,
            ep=1,
            dp=1,
            pp=1,
            dcp=dcp_degree,
            kv_split=dcp_degree,
            dispatch_regime="zero_floor",
        )
        bf16_us = scope_map(advisor.evaluate_scopes(base_profile, wl, chip))[
            "per_op"
        ].compute_us
        quant_us = scope_map(advisor.evaluate_scopes(quant_profile, wl, chip))[
            "per_op"
        ].compute_us
        deltas_us.append(quant_us - bf16_us)
    assert deltas_us[1] == pytest.approx(deltas_us[0], abs=2.0 * ROUND_HALF_UNIT_US)
    min_quant_overhead_us = 0.5
    assert deltas_us[0] > min_quant_overhead_us


def test_weight_dtype_alone_preserves_expert_act_and_same_byte_updates_source() -> None:
    """Verify isolated weight_dtype preserves expert_act_dtype and same-byte source."""
    hybrid_moe = make_profile(
        "hybrid-weight-only",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=8192,
        num_experts=16,
        top_k=2,
        moe_intermediate_size=1024,
        num_moe_layers=8,
        weight_dtype="bf16",
        expert_dtype="fp8",
        act_dtype="bf16",
        expert_act_dtype="fp8",
        kv_dtype="fp8",
    )
    hybrid_moe = replace(hybrid_moe, state_dtype="bf16")
    updated_w = models.resolve_model_profile(hybrid_moe, weight_dtype="fp8")
    assert updated_w.weight_dtype == "fp8"
    assert updated_w.act_dtype == "bf16"
    assert updated_w.expert_dtype == "fp8"
    assert updated_w.expert_act_dtype == "fp8"
    assert updated_w.dtype_source == "flag (weight_dtype)"

    same_byte_kv = models.resolve_model_profile(hybrid_moe, kv_dtype="int8")
    assert same_byte_kv.kv_dtype == "int8"
    assert same_byte_kv.dtype_source == "flag (kv_dtype)"
    same_byte_state = models.resolve_model_profile(hybrid_moe, state_dtype="fp16")
    assert same_byte_state.state_dtype == "fp16"
    assert same_byte_state.dtype_source == "flag (state_dtype)"


def test_validation_rejects_bad_moe_freq_and_partial_or_conflicting_hc() -> None:
    """Verify strict MoE frequency and HC/mHC validation across HF and preset inputs."""
    stride1_cfg = make_hf_config("moe", num_layers=4, num_experts=8)
    cast("dict[str, object]", stride1_cfg["text_config"])["moe_layer_freq"] = 1
    cast("dict[str, object]", stride1_cfg["text_config"])["first_k_dense_replace"] = 1
    expected_stride1_moe = 3
    assert (
        models.parse_hf_config_profile(stride1_cfg, name="stride1").num_moe_layers
        == expected_stride1_moe
    )

    for bad_freq in (2, 0, True, [1, 0]):
        bad_cfg = make_hf_config("moe", num_layers=4, num_experts=8)
        cast("dict[str, object]", bad_cfg["text_config"])["moe_layer_freq"] = bad_freq
        with pytest.raises(models.UnsupportedArchitectureError, match="moe_layer_freq"):
            models.parse_hf_config_profile(bad_cfg, name="bad-freq")

    for bad_hc_fields in (
        {"hc_count": 4},
        {"hc_lowrank": 32},
        {"hc_mult": 4},
        {"hc_sinkhorn_iters": 10},
        {"hc_count": 4, "hc_lowrank": 32, "hc_mult": 2},
        {"hc_mult": 4, "hc_sinkhorn_iters": 10, "hc_lowrank": 16},
    ):
        bad_hc_cfg = make_hf_config("dense")
        cast("dict[str, object]", bad_hc_cfg["text_config"]).update(bad_hc_fields)
        with pytest.raises(models.UnsupportedArchitectureError):
            models.parse_hf_config_profile(bad_hc_cfg, name="bad-hc")

    with pytest.raises(errors.MegakernelConfigError, match="lowrank_dim"):
        specs.HyperConnectionSpec(kind="lowrank", num_streams=4, lowrank_dim=0)
    with pytest.raises(errors.MegakernelConfigError, match="sinkhorn_iters"):
        specs.HyperConnectionSpec(kind="mhc", num_streams=4, sinkhorn_iters=0)
    with pytest.raises(errors.MegakernelConfigError, match="Unknown hyper_connection"):
        models.parse_preset_hyper_connection(
            {"kind": "mhc", "num_streams": 4, "sinkhorn_iters": 10, "extra": 1}
        )


def test_final_mixer_assigned_only_to_final_pp_stage() -> None:
    """Verify low-rank HC final mixer belongs strictly to the final PP stage."""
    plain_hc = specs.HyperConnectionSpec(
        kind="lowrank",
        num_streams=4,
        lowrank_dim=64,
        has_final_mixer=False,
    )
    final_hc = replace(plain_hc, has_final_mixer=True)
    plain_profile = make_profile(
        "hc-pp-plain-mixer",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=8192,
        weight_dtype="bf16",
        act_dtype="bf16",
        kv_dtype="bf16",
        hyper_connection=plain_hc,
    )
    final_profile = replace(
        plain_profile,
        name="hc-pp-final-mixer",
        hyper_connection=final_hc,
    )
    chip = make_chip()
    pp1_wl = make_workload("decode", batch=4, tp=2, ep=1, dp=1, pp=1)
    pp2_wl = make_workload("decode", batch=4, tp=2, ep=1, dp=1, pp=2)
    pp1_plain = scope_map(advisor.evaluate_scopes(plain_profile, pp1_wl, chip))
    pp1_final = scope_map(advisor.evaluate_scopes(final_profile, pp1_wl, chip))
    pp1_delta_us = (
        pp1_final["whole_step"].step_bound_us - pp1_plain["whole_step"].step_bound_us
    )
    assert pp1_delta_us > 0.0

    stage0_plain = advisor.evaluate_scopes(plain_profile, pp2_wl, chip)
    stage0_final = advisor.evaluate_scopes(final_profile, pp2_wl, chip)
    assert stage0_final == stage0_plain

    totals_plain = roofline.evaluate_pipeline_stage_totals(
        plain_profile, pp2_wl, chip, tuple(stage0_plain)
    )["whole_step"]
    totals_final = roofline.evaluate_pipeline_stage_totals(
        final_profile, pp2_wl, chip, tuple(stage0_final)
    )["whole_step"]
    assert totals_final.e2e_bound_us - totals_plain.e2e_bound_us == pytest.approx(
        pp1_delta_us, abs=4.0 * ROUND_HALF_UNIT_US
    )


def test_hf_fp8_quant_skip_moves_weight_block_k_to_expert_weight_block_k() -> None:
    """Verify FP8 quant skip moves weight_block_k into expert_weight_block_k."""
    fp8_block_k = 128
    explicit_block_k = 64
    dense_skip_modules = [
        module_name
        for layer_idx in range(4)
        for module_name in (
            f"model.layers.{layer_idx}.self_attn.q_proj",
            f"model.layers.{layer_idx}.self_attn.k_proj",
            f"model.layers.{layer_idx}.self_attn.v_proj",
            f"model.layers.{layer_idx}.self_attn.o_proj",
        )
    ]
    fp8_skip_config = make_hf_config("moe", num_layers=4, num_experts=16)
    fp8_skip_config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [fp8_block_k, fp8_block_k],
        "modules_to_not_convert": dense_skip_modules,
    }
    parsed_profile = models.parse_hf_config_profile(
        fp8_skip_config, name="fp8-dense-skip-block-k"
    )
    assert parsed_profile.weight_dtype == "bf16"
    assert parsed_profile.weight_block_k == 0
    assert parsed_profile.expert_dtype == "fp8"
    assert parsed_profile.expert_weight_block_k == fp8_block_k

    explicit_expert_config = make_hf_config("moe", num_layers=4, num_experts=16)
    explicit_expert_config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [fp8_block_k, fp8_block_k],
        "expert_weight_block_k": explicit_block_k,
        "modules_to_not_convert": dense_skip_modules,
    }
    explicit_profile = models.parse_hf_config_profile(
        explicit_expert_config, name="fp8-dense-skip-explicit-expert-block-k"
    )
    assert explicit_profile.weight_dtype == "bf16"
    assert explicit_profile.weight_block_k == 0
    assert explicit_profile.expert_dtype == "fp8"
    assert explicit_profile.expert_weight_block_k == explicit_block_k


@pytest.mark.parametrize("kv_only_dtype", sorted(constants.KV_ONLY_DTYPES))
def test_kv_only_dtypes_excluded_from_valid_act_dtypes_and_peak_flops(
    kv_only_dtype: str,
) -> None:
    """Reject KV-only dtypes in VALID_ACT_DTYPES, resolve_model_profile, peak_flops."""
    assert kv_only_dtype not in constants.VALID_ACT_DTYPES
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype") as exc_info:
        models.resolve_model_profile("qwen3.5-397b", act_dtype=kv_only_dtype)
    assert (
        "int4_per_token_head"
        not in str(exc_info.value).split("expected", maxsplit=1)[-1]
    )
    assert (
        "turboquant_4bit_nc"
        not in str(exc_info.value).split("expected", maxsplit=1)[-1]
    )
    chip = make_chip()
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype"):
        chip.peak_flops("bf16", kv_only_dtype)


@pytest.mark.parametrize(
    ("kv_dtype", "head_dim", "kv_lora_rank", "expected_reason", "expected_match"),
    [
        pytest.param(
            "turboquant_4bit_nc",
            64,
            0,
            "unsupported_kv_head_dim",
            "power-of-two head_dim",
            id="turboquant-head-dim-below-min",
        ),
        pytest.param(
            "turboquant_4bit_nc",
            192,
            0,
            "unsupported_kv_head_dim",
            "power-of-two head_dim",
            id="turboquant-head-dim-non-pow2",
        ),
        pytest.param(
            "turboquant_4bit_nc",
            128,
            512,
            "unsupported_mla_kv_dtype",
            "does not support MLA",
            id="turboquant-mla",
        ),
        pytest.param(
            "int4_per_token_head",
            128,
            512,
            "unsupported_mla_kv_dtype",
            "does not support MLA",
            id="int4-per-token-head-mla",
        ),
    ],
)
def test_kv_core_readiness_rejects_bad_head_dim_and_mla(
    kv_dtype: str,
    head_dim: int,
    kv_lora_rank: int,
    expected_reason: str,
    expected_match: str,
) -> None:
    """Reject non-power-of-2 / small TurboQuant head_dim and MLA KV-only dtypes."""
    base_profile = make_profile(
        "kv-core-readiness-negative",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
    )
    profile = replace(base_profile, kv_lora_rank=kv_lora_rank)
    workload = make_workload("decode", batch=4, tp=2, context=1024)
    reasons, has_hard = vmem.collect_validation_reasons(profile, workload)
    assert has_hard
    assert expected_reason in reasons
    chip = make_chip()
    with pytest.raises(errors.MegakernelConfigError, match=expected_match):
        advisor.evaluate_scopes(profile, workload, chip)


@pytest.mark.parametrize(
    ("quant_overrides", "expected_match"),
    [
        pytest.param(
            {"weight_block_size": [1, 16]},
            r"mxfp8 requires weight_block_size=\[1, 32\]",
            id="mxfp8-block-size-1-16",
        ),
        pytest.param(
            {"weight_block_size": [128, 128]},
            r"mxfp8 requires weight_block_size=\[1, 32\]",
            id="mxfp8-block-size-128-128",
        ),
        pytest.param(
            {
                "weight_block_size": [1, 32],
                "moe_quant_algo": "nvfp4",
                "moe_quant_format": "nvfp4-pack-quantized",
                "expert_dtype": "nvfp4",
                "group_size": 32,
            },
            "mxfp8 with NVFP4 experts requires group_size=16",
            id="nvfp4-group-size-32",
        ),
        pytest.param(
            {
                "weight_block_size": [1, 32],
                "moe_quant_algo": "nvfp4",
                "moe_quant_format": "nvfp4-pack-quantized",
                "expert_dtype": "nvfp4",
                "group_size": 16,
                "expert_weight_block_k": 32,
            },
            "mxfp8 with NVFP4 experts requires expert_weight_block_k=16",
            id="nvfp4-mismatched-expert-block-k",
        ),
    ],
)
def test_mxfp8_and_nvfp4_quant_rejections(
    quant_overrides: dict[str, object],
    expected_match: str,
) -> None:
    """Reject unsupported MXFP8 weight_block_size and NVFP4 group_size/block_k."""
    bad_cfg = make_hf_config("moe", num_layers=4, hidden_size=2048, num_experts=8)
    bad_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        **quant_overrides,
    }
    with pytest.raises(models.UnsupportedArchitectureError, match=expected_match):
        models.parse_hf_config_profile(bad_cfg, name="bad-mxfp8")
