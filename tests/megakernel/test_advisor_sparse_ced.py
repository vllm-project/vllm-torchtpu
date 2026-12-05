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
"""Physics, caching, VMEM, and CLI tests for sparse attention and CED execution."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_ACT_MB,
    ROUND_HALF_UNIT_HANDOFF_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_csa_shared_owner_profile,
    build_preset_workload,
    build_saturation_test_profiles,
    make_cache_owner,
    make_chip,
    make_hf_config,
    make_profile,
    make_sparse_spec,
    make_workload,
    measure_kv_context_delta_gb,
    register_synthetic_config,
    scope_map,
    write_single_preset_json,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    cli,
    constants,
    models,
    regimes,
    roofline,
    specs,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _validate_workload(
    profile: advisor.ModelProfile,
    chip: specs.ChipSpec,
    workload: advisor.WorkloadSpec,
) -> tuple[str, ...]:
    """Validate scalar budgets, sharding divisibility, and serving HBM pool fit."""
    reasons, has_hard = vmem.collect_validation_reasons(profile, workload, chip)
    if has_hard:
        return tuple(reasons)
    if advisor.advise(profile, workload, chip).hbm_pool_overflow:
        reasons.append("hbm_pool_overflow")
    return tuple(reasons)


def _expected_hbm_us(total_bytes: float, chip_spec: specs.ChipSpec) -> float:
    """Return expected HBM duration in microseconds rounded to report decimals."""
    return round(
        (total_bytes / chip_spec.hbm_bw_bytes_per_s) * 1e6,
        verdict.ROUND_US_DECIMALS,
    )


def _assert_rounded_per_op_hbm(
    scope: advisor.ScopeEstimate,
    expected_act_mb: float,
    expected_hbm_us: float,
) -> None:
    """Assert pre-rounded `act_hbm_mb` and `hbm_us` values within rounding bounds."""
    assert scope.act_hbm_mb == pytest.approx(
        expected_act_mb, abs=2.0 * ROUND_HALF_UNIT_ACT_MB
    )
    assert scope.hbm_us == pytest.approx(expected_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US)


def _assert_scope_hbm_and_act(
    scope: advisor.ScopeEstimate,
    expected_act_bytes: float,
    expected_total_bytes: float,
    chip_spec: specs.ChipSpec,
) -> None:
    """Assert scope `act_hbm_mb` and `hbm_us` match rounded byte totals."""
    act_hbm_mb_decimals = 3
    expected_act_mb = round(expected_act_bytes / 1e6, act_hbm_mb_decimals)
    expected_hbm_us = _expected_hbm_us(expected_total_bytes, chip_spec)
    _assert_rounded_per_op_hbm(scope, expected_act_mb, expected_hbm_us)


def _per_op_decode_compute_us(
    profile: models.ModelProfile,
    context_len: int,
    fast_io_chip: advisor.ChipSpec,
) -> float:
    """Return zero-floor per_op decode compute_us at context_len."""
    return scope_map(
        advisor.evaluate_scopes(
            profile,
            make_workload(
                "decode",
                batch=8,
                tp=8,
                context=context_len,
                dispatch_regime="zero_floor",
            ),
            fast_io_chip,
        )
    )["per_op"].compute_us


def _build_explicit_msa_owner_profile() -> models.ModelProfile:
    """Build a 60-layer MSA profile with explicit KV and index owner records."""
    num_layers = 60
    msa_owners_kv = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=256,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="kv_head_group",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    msa_index_owners = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=128,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    return make_profile(
        "msa-cache-check",
        num_layers=num_layers,
        hidden_size=6144,
        num_attention_heads=64,
        num_kv_heads=4,
        head_dim=128,
        dcp_span="tp_group",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=128,
            select_tokens=2048,
            index_heads=4,
            index_kv_heads=1,
            index_dim=128,
            kv_owners=msa_owners_kv,
            index_owners=msa_index_owners,
        ),
    )


def _json_scope_map(report_mapping: dict[str, object]) -> dict[str, dict[str, object]]:
    """Index serialized scope dictionaries in a CLI JSON report by scope name."""
    raw_scopes = specs.as_sequence(report_mapping.get("scopes"))
    assert raw_scopes is not None
    indexed: dict[str, dict[str, object]] = {}
    for entry in raw_scopes:
        scope_dict = specs.as_mapping(entry)
        assert scope_dict is not None
        indexed[str(scope_dict["scope"])] = dict(scope_dict)
    return indexed


def test_csa_shared_owner_kv_conservation_and_family_classification() -> None:
    """Verify CSA shared-owner KV byte conservation and non-DSA family tagging."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    assert not models.has_dsa_profile(csa_profile)
    assert "csa" in csa_profile.layer_families
    assert "dsa" not in csa_profile.layer_families
    assert csa_profile.index_topk == 0

    tpu7x = make_chip()
    context_low = 1000
    context_high = 101000
    batch_size = 8
    # Shared owners: sum((elems * elem_bytes + overhead) / record_tokens) across
    # KV + index (2148 B/tok).
    expected_linear_bytes_per_token = sum(
        (owner.record_elems * (owner.elem_bytes or 0.0) + owner.record_overhead_bytes)
        / owner.record_tokens
        for owner in (*csa_spec.kv_owners, *csa_spec.index_owners)
    )
    delta_tokens = batch_size * (context_high - context_low)
    delta_gb = measure_kv_context_delta_gb(
        csa_profile,
        make_workload("decode", batch=batch_size, tp=1, dp=8, context=context_low),
        context_high,
        tpu7x,
    )
    # dp=8 splits batch_size=8 -> batch_local=1 per rank.
    per_rank_delta_tokens = delta_tokens // 8
    slope = (delta_gb * BYTES_PER_GB) / per_rank_delta_tokens
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / per_rank_delta_tokens.
    slope_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / per_rank_delta_tokens
    assert slope == pytest.approx(
        expected_linear_bytes_per_token, abs=slope_rounding_bound
    )
    # Unshared 40-layer upper bound: rate-1 FP8 KV + index (with 4 B overhead each).
    owner_overhead_bytes = 4.0
    unshared_kv_bytes = csa_profile.head_dim * 1.0 + owner_overhead_bytes
    unshared_index_bytes = csa_spec.index_dim * 1.0 + owner_overhead_bytes
    unshared_forty_layer_bytes_per_token = float(
        csa_profile.num_layers * (unshared_kv_bytes + unshared_index_bytes)
    )
    assert slope < unshared_forty_layer_bytes_per_token


def test_sparse_attn_swa_qsa_msa_saturation_and_monotonicity() -> None:
    """Verify SWA invariance and QSA/MSA window plus topk compute saturation."""
    fast_io_chip = make_chip(
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
    )
    contexts = (128, 2048, 32768, 262144)
    profile_cases = build_saturation_test_profiles()
    swa_only_profile = profile_cases[0][0]
    for profile, saturation_context_cap in profile_cases:
        compute_us_by_context = [
            _per_op_decode_compute_us(profile, context_len, fast_io_chip)
            for context_len in contexts
        ]
        for prev_compute_us, next_compute_us in pairwise(compute_us_by_context):
            assert next_compute_us >= prev_compute_us
        if profile is swa_only_profile:
            assert compute_us_by_context[0] == pytest.approx(compute_us_by_context[-1])
        else:
            compute_at_saturation = _per_op_decode_compute_us(
                profile, saturation_context_cap, fast_io_chip
            )
            mid_to_high_slope = (compute_us_by_context[2] - compute_at_saturation) / (
                contexts[2] - saturation_context_cap
            )
            high_to_max_slope = (
                compute_us_by_context[3] - compute_us_by_context[2]
            ) / (contexts[3] - contexts[2])
            assert compute_at_saturation > compute_us_by_context[0]
            slope_tol = (2.0 * ROUND_HALF_UNIT_US) / (
                contexts[2] - saturation_context_cap
            ) + (2.0 * ROUND_HALF_UNIT_US) / (contexts[3] - contexts[2])
            assert mid_to_high_slope == pytest.approx(high_to_max_slope, abs=slope_tol)


def test_wide_dcp_kv_head_replication_and_pure_kv_conservation() -> None:
    """Verify Wide-DCP KV-head group counts and pure-KV byte conservation."""
    num_layers = 60
    num_kv_heads = 4
    head_dim = 128
    index_dim = 128
    wide_dcp_int4_profile = make_profile(
        "msa-int4-test",
        num_layers=num_layers,
        hidden_size=6144,
        num_attention_heads=64,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=12288,
        moe_intermediate_size=3072,
        shared_expert_intermediate_size=3072,
        num_experts=128,
        top_k=4,
        num_moe_layers=57,
        kv_dtype="int4_per_token_head",
        dcp_span="tp_group",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=128,
            select_tokens=2048,
            index_heads=4,
            index_kv_heads=1,
            index_dim=index_dim,
        ),
    )
    assert wide_dcp_int4_profile.dcp_span == "tp_group"

    tpu7x = make_chip()
    stored_bytes_by_dcp: dict[int, float] = {}
    batch_size = 8
    context_high = 32768
    context_low = 1024
    tp_degree = 8
    min_replicated_dcp = 2
    int4_elem_bytes = constants.DTYPE_BYTES["int4_per_token_head"]
    # Total pure K+V across all KV heads: 2 * 4 * 128 * 0.5 = 512 B/tok.
    conserved_tp_pure_kv = 2.0 * num_kv_heads * head_dim * int4_elem_bytes
    # Index payload+scale (128 * 0.5 + 4 = 68 B) + 1 KV scale tile (32 B) = 100 B.
    constant_index_scale_per_stored_token = (
        index_dim * int4_elem_bytes
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    )
    context_delta_denom = batch_size * num_layers * (context_high - context_low)
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / context_delta_denom.
    context_tok_bytes_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / context_delta_denom
    for dcp_degree in (1, 2, 4, 8):
        kv_delta_bytes = (
            measure_kv_context_delta_gb(
                wide_dcp_int4_profile,
                make_workload(
                    "decode",
                    batch=batch_size,
                    tp=tp_degree,
                    ep=8,
                    dcp=dcp_degree,
                    context=context_low,
                ),
                context_high,
                tpu7x,
            )
            * BYTES_PER_GB
        )
        bytes_per_context_token_layer_rank = kv_delta_bytes / context_delta_denom
        bytes_per_stored_token_layer_rank = (
            bytes_per_context_token_layer_rank * dcp_degree
        )
        stored_bytes_by_dcp[dcp_degree] = bytes_per_stored_token_layer_rank
        index_scale_bytes_per_rank = constant_index_scale_per_stored_token / dcp_degree
        pure_kv_rank = bytes_per_context_token_layer_rank - index_scale_bytes_per_rank
        if dcp_degree >= min_replicated_dcp:
            assert tp_degree * pure_kv_rank == pytest.approx(
                conserved_tp_pure_kv, abs=tp_degree * context_tok_bytes_bound
            )

    for dcp_degree in (1, 2, 4, 8):
        # Under tp_group span, local KV heads grow from ceil(4/8)=1 up to 4.
        local_kv_heads = min(
            num_kv_heads, max(1, math.ceil((num_kv_heads * dcp_degree) / tp_degree))
        )
        scale_tiles = max(
            1, math.ceil(local_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
        )
        expected_bytes = (
            2.0 * local_kv_heads * head_dim * int4_elem_bytes
            + scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
            + index_dim * int4_elem_bytes
            + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        )
        assert stored_bytes_by_dcp[dcp_degree] == pytest.approx(
            expected_bytes, abs=dcp_degree * context_tok_bytes_bound
        )
    assert stored_bytes_by_dcp[2] < stored_bytes_by_dcp[4] < stored_bytes_by_dcp[8]


def test_wide_dcp_pcp_tp_divisibility_validation() -> None:
    """Verify PCP*TP divisibility passes GLM-5.2 Wide-DCP and rejects invalid span."""
    tpu7x = make_chip()
    glm_profile = models.resolve_model_profile("glm-5.2")
    wide_pcp_workload = make_workload(
        "prefill", batch=1, isl=4096, tp=8, ep=8, pcp=2, dcp=16
    )
    assert "dcp_not_dividing_tp" not in _validate_workload(
        glm_profile, tpu7x, wide_pcp_workload
    )
    glm_report = advisor.advise(glm_profile, wide_pcp_workload, tpu7x)
    assert glm_report.scopes[0].feasible
    wide_pcp_ep16_workload = replace(wide_pcp_workload, ep=16)
    assert _validate_workload(glm_profile, tpu7x, wide_pcp_ep16_workload) == ()

    tp_group_msa_profile = make_profile(
        "msa-tp-group-check",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        dcp_span="tp_group",
        sparse_attn=make_sparse_spec(kind="msa", window_tokens=128, select_tokens=2048),
    )
    invalid_tp_group_workload = make_workload(
        "prefill", batch=1, isl=4096, tp=8, ep=8, pcp=2, dcp=16
    )
    assert "dcp_not_dividing_tp" in _validate_workload(
        tp_group_msa_profile, tpu7x, invalid_tp_group_workload
    )
    with pytest.raises(errors.MegakernelConfigError, match="dcp_not_dividing_tp"):
        vmem.validate_advise_inputs(tp_group_msa_profile, invalid_tp_group_workload)


@pytest.mark.parametrize(
    ("kv_dtype_name", "dcp_degree"),
    [
        pytest.param(dtype_name, dcp_val, id=f"{dtype_name}-dcp{dcp_val}")
        for dtype_name in ("int4_per_token_head", "fp8", "bf16")
        for dcp_val in (2, 4, 8)
    ],
)
def test_msa_explicit_owners_scale_kv_cache_bytes_across_dtypes_and_dcp(
    kv_dtype_name: str,
    dcp_degree: int,
) -> None:
    """Verify explicit MSA owner cache bytes across int4, fp8, bf16, and DCP."""
    base_msa_profile = _build_explicit_msa_owner_profile()
    num_layers = base_msa_profile.num_layers
    num_kv_heads = base_msa_profile.num_kv_heads
    head_dim = base_msa_profile.head_dim
    assert base_msa_profile.sparse_attn is not None
    index_dim = base_msa_profile.sparse_attn.index_dim
    tpu7x = make_chip()
    batch_size = 8
    tp_degree = 8
    context_low = 1024
    context_high = 32768
    context_delta_denom = batch_size * num_layers * (context_high - context_low)
    # Two 3-decimal hbm_used_gb terms enter -> 10^-3 GB / context_delta_denom.
    context_tok_bytes_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / context_delta_denom
    profile_with_dtype = models.finalize_model_profile(
        replace(base_msa_profile, kv_dtype=kv_dtype_name)
    )
    elem_bytes = constants.DTYPE_BYTES[kv_dtype_name]
    is_int4 = kv_dtype_name == "int4_per_token_head"
    delta_bytes = (
        measure_kv_context_delta_gb(
            profile_with_dtype,
            make_workload(
                "decode",
                batch=batch_size,
                tp=tp_degree,
                dcp=dcp_degree,
                context=context_low,
            ),
            context_high,
            tpu7x,
        )
        * BYTES_PER_GB
    )
    measured_bytes = delta_bytes * dcp_degree / context_delta_denom
    # Stored bytes/tok/rank = KV + index + int4 scale overhead.
    local_kv_heads = min(
        num_kv_heads, max(1, math.ceil((num_kv_heads * dcp_degree) / tp_degree))
    )
    scale_tiles = max(
        1, math.ceil(local_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
    )
    expected_bytes = (
        local_kv_heads * (2 * head_dim * elem_bytes)
        + (scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK if is_int4 else 0.0)
        + index_dim * elem_bytes
        + (constants.INT4_INDEX_SCALE_OVERHEAD_BYTES if is_int4 else 0.0)
    )
    assert measured_bytes == pytest.approx(
        expected_bytes, abs=dcp_degree * context_tok_bytes_bound
    )


def test_msa_dcp_collective_time_increases_under_dcp() -> None:
    """Verify MSA DCP collective latency matches derived DCP gather and hop bounds."""
    base_msa_profile = _build_explicit_msa_owner_profile()
    tpu7x = make_chip()
    tp_ranks = 8
    dcp_ranks = 4
    batch_size = 8
    msa_dcp1 = advisor.advise(
        base_msa_profile,
        make_workload("decode", batch=batch_size, tp=tp_ranks, dcp=1, context=4096),
        tpu7x,
    )
    msa_dcp4 = advisor.advise(
        base_msa_profile,
        make_workload(
            "decode", batch=batch_size, tp=tp_ranks, dcp=dcp_ranks, context=4096
        ),
        tpu7x,
    )
    per_op_dcp1 = scope_map(msa_dcp1.scopes)["per_op"]
    per_op_dcp4 = scope_map(msa_dcp4.scopes)["per_op"]
    local_heads = base_msa_profile.num_attention_heads // tp_ranks
    bytes_per_head_tok = float(
        constants.BF16_BYTES
    ) * base_msa_profile.head_dim + float(constants.FP32_BYTES) * (
        base_msa_profile.head_dim + constants.LSE_SCALARS_PER_HEAD
    )
    dcp_wire_bytes = (
        base_msa_profile.num_layers
        * (dcp_ranks - 1)
        * batch_size
        * local_heads
        * bytes_per_head_tok
    )
    dcp_hops = round(math.log2(dcp_ranks))
    expected_per_op_dcp_delta_us = (
        dcp_wire_bytes / tpu7x.ici_egress_bw_bytes_per_s
        + base_msa_profile.num_layers
        * constants.DCP_COLLECTIVES_PER_ATTN_LAYER
        * dcp_hops
        * tpu7x.collective_latency_s
    ) * 1e6
    assert (per_op_dcp4.comm_us - per_op_dcp1.comm_us) == pytest.approx(
        expected_per_op_dcp_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    whole_dcp1 = scope_map(msa_dcp1.scopes)["whole_step"]
    whole_dcp4 = scope_map(msa_dcp4.scopes)["whole_step"]
    assert whole_dcp4.comm_us > whole_dcp1.comm_us
    assert (whole_dcp4.step_achievable_us - whole_dcp1.step_achievable_us) > 0.0


def test_hf_csa_grouped_o_lora_parsing() -> None:
    """Verify HF CSA grouped o_lora_rank and o_groups TP1 and TP16 attention params."""
    csa_compress_ratios = [0, 0, *([2] * 18), *([1] * 20), 0, 0, 0]
    hidden_size = 5120
    num_attention_heads = 64
    num_kv_heads = 1
    head_dim = 512
    q_lora_rank = 1280
    o_lora_rank = 1024
    o_groups = 8
    csa_grouped_o_lora_config = make_hf_config(
        "csa",
        num_layers=40,
        hidden_size=hidden_size,
        sliding_window=128,
        text_overrides={
            "intermediate_size": 0,
            "moe_intermediate_size": 2304,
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
            "compress_ratios": csa_compress_ratios,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
        },
        quant_overrides={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    )
    csa_grouped_o_lora_profile = models.parse_hf_config_profile(
        csa_grouped_o_lora_config, name="csa-grouped-o-lora-primitives"
    )
    # TP1 CSA grouped-LoRA attention: Q_a+Q_b + shared-MQA KV + O_a + O_b (126,615,552).
    q_dim_tp1 = num_attention_heads * head_dim
    expected_csa_tp1_attn_params = float(
        q_lora_rank * hidden_size
        + q_dim_tp1 * q_lora_rank
        + num_kv_heads * head_dim * hidden_size
        + o_lora_rank * q_dim_tp1
        + hidden_size * (o_groups * o_lora_rank)
    )
    tp_16 = 16
    # TP16 O_lora_a: o_lora_rank * ((num_attention_heads // 16) * head_dim) = 2,097,152.
    q_dim_tp16 = (num_attention_heads // tp_16) * head_dim
    expected_csa_tp16_o_lora_a_params = float(o_lora_rank * q_dim_tp16)
    assert csa_grouped_o_lora_profile.sparse_attn is not None
    assert csa_grouped_o_lora_profile.sparse_attn.kind == "csa"
    assert roofline.compute_attention_params(csa_grouped_o_lora_profile, 1, 1, 1)[
        3
    ] == pytest.approx(expected_csa_tp1_attn_params)
    tp16_with_o_lora = roofline.compute_attention_params(
        csa_grouped_o_lora_profile, tp_16, 1, 1
    )[3]
    tp16_zero_o_lora_a = float(
        q_lora_rank * hidden_size
        + q_dim_tp16 * q_lora_rank
        + num_kv_heads * head_dim * hidden_size
        + hidden_size * ((o_groups * o_lora_rank) // tp_16)
    )
    assert tp16_with_o_lora - tp16_zero_o_lora_a == pytest.approx(
        expected_csa_tp16_o_lora_a_params
    )


def test_hf_msa_moe_layer_freq_and_dcp_span_parsing() -> None:
    """Verify HF MSA moe_layer_freq and tp_group dcp_span parsing."""
    msa_moe_config: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "hidden_size": 6144,
            "intermediate_size": 3072,
            "dense_intermediate_size": 12288,
            "shared_intermediate_size": 3072,
            "num_hidden_layers": 60,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "n_shared_experts": 1,
            "moe_layer_freq": [0, 0, 0, *([1] * 57)],
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_index_dim": 128,
                "sparse_num_index_heads": 4,
                "sparse_topk_blocks": 16,
                "sparse_block_size": 128,
                "sparse_local_block": 1,
            },
        },
    }
    msa_moe_profile = models.parse_hf_config_profile(msa_moe_config, name="msa-prim")
    expected_dense_inter = 12288
    expected_moe_inter = 3072
    expected_moe_layers = 57
    assert msa_moe_profile.intermediate_size == expected_dense_inter
    assert msa_moe_profile.moe_intermediate_size == expected_moe_inter
    assert msa_moe_profile.shared_expert_intermediate_size == expected_moe_inter
    assert msa_moe_profile.num_moe_layers == expected_moe_layers
    assert msa_moe_profile.dcp_span == "tp_group"


def test_cli_and_layout_execution_ced_boundary(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `--execution`, layout/regime execution propagation, and CED CLI JSON."""
    parser = cli.build_parser()
    parsed = parser.parse_args(
        ["--model", "qwen3.5-397b", "--phase", "prefill", "--execution", "ced"]
    )
    assert parsed.execution == "ced"

    ced_model = "synthetic-ced-boundary-model"
    ced_config = make_hf_config(
        "csa", num_layers=40, ced_boundary=20, sliding_window=128
    )
    ced_config_path = register_synthetic_config(
        monkeypatch, tmp_path / ced_model, ced_model, ced_config
    )
    ced_cli_results: dict[str, dict[str, dict[str, object]]] = {}
    for execution_mode in ("full", "ced"):
        assert (
            cli.main(
                [
                    "--config",
                    str(ced_config_path),
                    "--phase",
                    "prefill",
                    "--tp",
                    "8",
                    "--isl",
                    "4096",
                    "--execution",
                    execution_mode,
                    "--json",
                ]
            )
            == 0
        )
        cli_payload = json.loads(capsys.readouterr().out)
        assert cli_payload["model"] == ced_model
        ced_cli_results[execution_mode] = _json_scope_map(cli_payload)

    tpu7x = advisor.resolve_chip_spec("tpu7x")
    ced_profile_loaded = models.resolve_model_profile(str(ced_config_path))
    expected_scopes_by_mode = {
        mode: scope_map(
            advisor.evaluate_scopes(
                ced_profile_loaded,
                make_workload(
                    "prefill",
                    batch=1,
                    tp=8,
                    isl=4096,
                    execution=mode,
                ),
                tpu7x,
            )
        )["per_op"]
        for mode in ("full", "ced")
    }
    for mode, expected_scope in expected_scopes_by_mode.items():
        assert specs.scalar_float(
            ced_cli_results[mode]["per_op"]["compute_us"], "compute_us"
        ) == pytest.approx(expected_scope.compute_us, abs=ROUND_HALF_UNIT_US)
        assert specs.scalar_float(
            ced_cli_results[mode]["per_op"]["act_hbm_mb"], "act_hbm_mb"
        ) == pytest.approx(expected_scope.act_hbm_mb, abs=0.001)
    assert (
        expected_scopes_by_mode["ced"].compute_us
        < expected_scopes_by_mode["full"].compute_us
    )
    assert (
        expected_scopes_by_mode["ced"].act_hbm_mb
        < expected_scopes_by_mode["full"].act_hbm_mb
    )

    preset_ced_workload = build_preset_workload(
        "qwen3.5-397b", "prefill", execution="ced"
    )
    assert preset_ced_workload.effective_execution == "ced"

    layout = models.parse_parallel_layout(
        {"tp": 1, "ep": 8, "dp": 8, "execution": "ced"}
    )
    assert layout.execution == "ced"
    with pytest.raises(errors.MegakernelConfigError, match="execution must be one of"):
        models.parse_parallel_layout({"tp": 1, "ep": 1, "execution": "bogus"})

    chip_spec = make_chip()
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        advisor.recommend_parallelism(
            models.resolve_model_profile("qwen3.5-397b"),
            chip_spec,
            options=regimes.ParallelismSearchOptions(execution="ced"),
        )
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        advisor.advise_regimes(
            "qwen3.5-397b",
            chip_spec,
            options=advisor.RegimeSweepOptions(
                base_workload=make_workload("decode", tp=1, execution="ced")
            ),
        )

    ced_profile = models.resolve_model_profile(str(ced_config_path))
    rec_ced = advisor.recommend_parallelism(
        ced_profile,
        chip_spec,
        options=regimes.ParallelismSearchOptions(phase="prefill", execution="ced"),
    )
    assert rec_ced.execution == "ced"
    rec_preserved = advisor.recommend_parallelism(
        ced_profile,
        chip_spec,
        options=regimes.ParallelismSearchOptions(
            phase="prefill",
            base_workload=make_workload("prefill", execution="ced"),
        ),
    )
    assert rec_preserved.execution == "ced"

    for bad_exec in ("bogus", 123):
        with pytest.raises(errors.MegakernelConfigError, match="execution"):
            regimes.ParallelismSearchOptions(
                execution=cast("constants.ExecutionMode", bad_exec)
            )


def test_csa_ced_boundary_uses_explicit_config_or_defaults_zero() -> None:
    """Verify CSA CED boundary uses explicit config and defaults to zero."""
    expected_layers = 40
    expected_explicit_boundary = 12
    candidate_source_layer = 18
    base_text: dict[str, object] = {
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": expected_layers,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 129280,
        "kv_source_layer_ids": list(range(expected_layers)),
        "index_source_layer_ids": list(range(expected_layers)),
        "compress_ratios": [4] * expected_layers,
        "candidate_source_layer_id": candidate_source_layer,
        "candidate_topk_blocks": 16,
        "candidate_block_size": 128,
        "index_topk": 2048,
        "index_n_heads": 8,
        "index_head_dim": 128,
    }
    explicit_boundary_profile = models.parse_hf_config_profile(
        {
            "text_config": {
                **base_text,
                "ced_boundary": expected_explicit_boundary,
            }
        },
        name="csa-explicit-test",
    )
    assert explicit_boundary_profile.ced_boundary == expected_explicit_boundary

    default_ced_profile = models.parse_hf_config_profile(
        {"text_config": base_text},
        name="csa-default-zero-test",
    )
    assert default_ced_profile.ced_boundary == 0


def test_qsa_select_tokens_matches_non_divisible_budget() -> None:
    """Verify QSA selected token count rounds up to block boundary minus 1."""
    indexer_budget = 2050
    indexer_compress_ratio = 4
    # Indexer block alignment rounds up a full block and subtracts 1 slot.
    expected_select_tokens = (
        indexer_budget // indexer_compress_ratio + 1
    ) * indexer_compress_ratio - 1
    qsa_config: dict[str, object] = {
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 8,
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 248320,
            "indexer_budget": indexer_budget,
            "indexer_compress_ratio": indexer_compress_ratio,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
        }
    }
    profile = models.parse_hf_config_profile(qsa_config, name="qsa-nondiv-test")
    assert profile.sparse_attn is not None
    assert profile.sparse_attn.select_tokens == expected_select_tokens


def test_sparse_attn_dcp_uses_non_dsa_collective_hop_counts() -> None:
    """Verify sparse attention with DCP > 1 counts DCP and indexer radix hops."""
    msa_profile = make_profile(
        "msa-dcp-hops-test",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        dcp_span="tp_group",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=128,
            select_tokens=512,
            index_heads=4,
            index_dim=128,
        ),
    )
    msa_no_gather_profile = replace(
        msa_profile,
        name="msa-dcp-no-gather-test",
        sparse_attn=replace(
            cast("specs.SparseAttnSpec", msa_profile.sparse_attn),
            select_tokens=4096,
        ),
    )
    tpu7x = make_chip()
    workload_dcp1 = make_workload(
        "decode", batch=8, tp=4, dcp=1, kv_split=1, context=4096
    )
    workload_dcp4 = make_workload(
        "decode", batch=8, tp=4, dcp=4, kv_split=4, context=4096
    )
    report_dcp1 = advisor.advise(msa_profile, workload_dcp1, tpu7x)
    report_dcp4 = advisor.advise(msa_profile, workload_dcp4, tpu7x)
    report_dcp4_no_gather = advisor.advise(msa_no_gather_profile, workload_dcp4, tpu7x)

    dcp_hops = round(math.log2(4))
    expected_non_dsa_hops = (
        msa_profile.num_layers * constants.DCP_COLLECTIVES_PER_ATTN_LAYER * dcp_hops
    )
    expected_indexer_extra_hops = (
        (constants.INDEXER_RADIX_PASSES - 1) * msa_profile.num_layers * dcp_hops
    )
    whole_dcp1 = scope_map(report_dcp1.scopes)["whole_step"]
    whole_dcp4 = scope_map(report_dcp4.scopes)["whole_step"]
    whole_dcp4_no_gather = scope_map(report_dcp4_no_gather.scopes)["whole_step"]

    expected_dcp_wire_bytes = (
        msa_profile.num_layers
        * (4 - 1)
        * 8
        * (msa_profile.num_attention_heads // 4)
        * (
            float(constants.BF16_BYTES) * msa_profile.head_dim
            + float(constants.FP32_BYTES)
            * (msa_profile.head_dim + constants.LSE_SCALARS_PER_HEAD)
        )
    )
    expected_floor_comm_delta_us = (
        expected_dcp_wire_bytes / tpu7x.ici_egress_bw_bytes_per_s
        + expected_non_dsa_hops * tpu7x.collective_latency_s
    ) * 1e6
    assert (whole_dcp4.comm_us - whole_dcp1.comm_us) == pytest.approx(
        expected_floor_comm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    eta_ici = workload_dcp4.efficiency.eta_ici
    lat_lo_us = 100.0
    lat_hi_us = 200.0
    chip_lat_lo = replace(
        tpu7x,
        collective_latency_s=lat_lo_us * 1e-6,
        collective_latency_us_bracket=(lat_lo_us, lat_lo_us),
    )
    chip_lat_hi = replace(
        tpu7x,
        collective_latency_s=lat_hi_us * 1e-6,
        collective_latency_us_bracket=(lat_hi_us, lat_hi_us),
    )
    gather_slope_us = (
        scope_map(advisor.evaluate_scopes(msa_profile, workload_dcp4, chip_lat_hi))[
            "whole_step"
        ].step_achievable_us
        - scope_map(advisor.evaluate_scopes(msa_profile, workload_dcp4, chip_lat_lo))[
            "whole_step"
        ].step_achievable_us
    )
    no_gather_slope_us = (
        scope_map(
            advisor.evaluate_scopes(msa_no_gather_profile, workload_dcp4, chip_lat_hi)
        )["whole_step"].step_achievable_us
        - scope_map(
            advisor.evaluate_scopes(msa_no_gather_profile, workload_dcp4, chip_lat_lo)
        )["whole_step"].step_achievable_us
    )
    expected_hop_slope_us = (
        expected_indexer_extra_hops * (lat_hi_us - lat_lo_us) / eta_ici
    )
    assert (gather_slope_us - no_gather_slope_us) == pytest.approx(
        expected_hop_slope_us, abs=4.0 * ROUND_HALF_UNIT_US
    )
    expected_indexer_hop_us = (
        expected_indexer_extra_hops * tpu7x.collective_latency_s * 1e6
    ) / eta_ici
    min_hop_fraction = 0.9
    assert (
        whole_dcp4.step_achievable_us - whole_dcp4_no_gather.step_achievable_us
    ) > expected_indexer_hop_us * min_hop_fraction
    dcp1_lat_entry = next(
        item
        for item in report_dcp1.unresolved_assumptions
        if item.get("name") == "collective_latency_us"
    )
    dcp4_lat_entry = next(
        item
        for item in report_dcp4.unresolved_assumptions
        if item.get("name") == "collective_latency_us"
    )
    lat_band = dcp4_lat_entry["band"]
    assert isinstance(lat_band, list)
    expected_lat_span_us = float(lat_band[1]) - float(lat_band[0])
    assert (
        specs.scalar_float(dcp4_lat_entry["sensitivity_us"], "sensitivity_us")
        - specs.scalar_float(dcp1_lat_entry["sensitivity_us"], "sensitivity_us")
    ) == pytest.approx(expected_non_dsa_hops * expected_lat_span_us, abs=0.01)


def test_sparse_kv_gather_prefill_uses_query_blocks_not_active_tokens() -> None:
    """Verify sparse KV gather uses query blocks and strict uses kv_read_batches."""
    tpu7x_chip = make_chip()
    hbm_chip = make_chip("hbm")
    hbm_bandwidth = tpu7x_chip.hbm_bw_bytes_per_s
    num_layers = 1
    hidden_size = 4096
    num_attention_heads = 32
    num_kv_heads = 8
    head_dim = 128
    select_tokens = 512
    kv_record_elems = 512
    kv_elem_bytes = 1.0
    csa_sparse_spec = make_sparse_spec(
        kind="csa",
        window_tokens=0,
        select_tokens=select_tokens,
        index_heads=0,
        index_dim=0,
        kv_owners=(
            make_cache_owner(
                layer=0,
                record_tokens=1.0,
                record_elems=kv_record_elems,
                elem_bytes=kv_elem_bytes,
                record_overhead_bytes=0.0,
                replication="per_rank",
                users=(0,),
            ),
        ),
    )
    csa_profile = make_profile(
        "sparse-gather-prefill-test",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=csa_sparse_spec,
    )
    attention_weight_bytes = (
        2
        * (num_attention_heads * head_dim + num_kv_heads * head_dim)
        * hidden_size
        * constants.DTYPE_BYTES["fp8"]
    )
    prefill_isl = 4096
    prefill_workload = make_workload(
        "prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        dispatch_regime="zero_floor",
    )
    prefill_query_blocks = math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
    aligned_record_bytes = (
        math.ceil((kv_record_elems * kv_elem_bytes) / constants.HBM_CACHELINE_BYTES)
        * constants.HBM_CACHELINE_BYTES
    )
    expected_gather_bytes = prefill_query_blocks * select_tokens * aligned_record_bytes
    prefill_base_act_bytes = (
        4 * 1 * num_layers * prefill_isl * hidden_size * constants.BF16_BYTES
    )
    expected_prefill_hbm_bytes = (
        attention_weight_bytes
        + prefill_base_act_bytes
        + (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR) * expected_gather_bytes
    )
    expected_prefill_hbm_us = round(
        (expected_prefill_hbm_bytes / hbm_bandwidth) * 1e6, 2
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    prefill_per_op = scope_map(
        advisor.evaluate_scopes(csa_profile, prefill_workload, hbm_chip)
    )["per_op"]
    assert prefill_per_op.hbm_us == pytest.approx(
        expected_prefill_hbm_us, abs=us_rounding_bound
    )

    doubled_select_profile = models.finalize_model_profile(
        replace(
            csa_profile,
            sparse_attn=replace(csa_sparse_spec, select_tokens=2 * select_tokens),
        )
    )
    doubled_select_per_op = scope_map(
        advisor.evaluate_scopes(doubled_select_profile, prefill_workload, hbm_chip)
    )["per_op"]
    expected_select_delta_us = (
        (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
        * expected_gather_bytes
        / hbm_bandwidth
    ) * 1e6
    assert (doubled_select_per_op.hbm_us - prefill_per_op.hbm_us) == pytest.approx(
        expected_select_delta_us, abs=us_rounding_bound
    )

    chunk_tokens = 128
    chunked_profile = models.finalize_model_profile(
        replace(
            csa_profile,
            sparse_attn=replace(csa_sparse_spec, select_tokens=8192),
        )
    )
    chunked_workload = make_workload(
        "prefill",
        batch=4,
        isl=prefill_isl,
        chunk_size=chunk_tokens,
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        dispatch_regime="zero_floor",
    )
    kv_read_batches = 1.0
    raw_chunked_ctx = (prefill_isl - chunk_tokens) + (chunk_tokens + 1) / 2.0
    expected_strict_bytes = (
        kv_read_batches * raw_chunked_ctx * (kv_record_elems * kv_elem_bytes)
    )
    chunked_base_act_bytes = (
        4 * 1 * num_layers * chunk_tokens * hidden_size * constants.BF16_BYTES
    )
    expected_chunked_hbm_us = round(
        (
            (attention_weight_bytes + chunked_base_act_bytes + expected_strict_bytes)
            / hbm_bandwidth
        )
        * 1e6,
        2,
    )
    chunked_per_op = scope_map(
        advisor.evaluate_scopes(chunked_profile, chunked_workload, hbm_chip)
    )["per_op"]
    assert chunked_per_op.hbm_us == pytest.approx(
        expected_chunked_hbm_us, abs=us_rounding_bound
    )

    doubled_isl_per_op = scope_map(
        advisor.evaluate_scopes(
            chunked_profile, replace(chunked_workload, isl=2 * prefill_isl), hbm_chip
        )
    )["per_op"]
    expected_isl_delta_us = (
        kv_read_batches
        * prefill_isl
        * (kv_record_elems * kv_elem_bytes)
        / hbm_bandwidth
    ) * 1e6
    assert (doubled_isl_per_op.hbm_us - chunked_per_op.hbm_us) == pytest.approx(
        expected_isl_delta_us, abs=us_rounding_bound
    )


def test_msa_verify_gather_uses_query_blocks() -> None:
    """Verify MSA verify KV gather steps across MSA_VERIFY_BLOCK_TOKENS=8."""
    tpu7x_chip = make_chip()
    hbm_chip = make_chip("hbm")
    hbm_bandwidth = tpu7x_chip.hbm_bw_bytes_per_s
    num_layers = 1
    hidden_size = 4096
    num_attention_heads = 32
    head_dim = 128
    msa_tile_tokens = constants.ATTN_TILE_TOKENS
    msa_select_tokens = 2048
    msa_verify_block_tokens = constants.MSA_VERIFY_BLOCK_TOKENS
    verify_batch = 4
    msa_profile = make_profile(
        "msa-verify-gather-test",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=msa_select_tokens,
            index_heads=0,
            index_dim=0,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=float(msa_tile_tokens),
                    record_elems=msa_tile_tokens * 2 * head_dim,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="kv_head_group",
                    users=(0,),
                ),
            ),
        ),
    )
    selected_pages = msa_select_tokens / msa_tile_tokens
    msa_page_bytes = float(msa_tile_tokens * 2 * head_dim)
    msa_weight_bytes = (
        2
        * (num_attention_heads * head_dim + 1 * head_dim)
        * hidden_size
        * constants.DTYPE_BYTES["fp8"]
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    hbm_us_by_spec: dict[int, float] = {}
    spec_count_three = 3
    spec_count_seven = 7
    spec_count_eight = 8
    for verify_spec_tokens in (spec_count_three, spec_count_seven, spec_count_eight):
        verify_tokens_per_req = verify_spec_tokens + 1
        verify_workload = make_workload(
            "verify",
            batch=verify_batch,
            spec_tokens=verify_spec_tokens,
            context=8192,
            tp=1,
            ep=1,
            dp=1,
            pp=1,
            dispatch_regime="zero_floor",
        )
        verify_query_blocks = verify_batch * math.ceil(
            verify_tokens_per_req / msa_verify_block_tokens
        )
        expected_verify_gather_bytes = (
            verify_query_blocks * selected_pages * msa_page_bytes
        )
        verify_active_tokens = verify_batch * verify_tokens_per_req
        verify_base_act_bytes = (
            4
            * 1
            * num_layers
            * verify_active_tokens
            * hidden_size
            * constants.BF16_BYTES
        )
        expected_verify_hbm_us = round(
            (
                (
                    msa_weight_bytes
                    + verify_base_act_bytes
                    + (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
                    * expected_verify_gather_bytes
                )
                / hbm_bandwidth
            )
            * 1e6,
            2,
        )
        verify_per_op = scope_map(
            advisor.evaluate_scopes(msa_profile, verify_workload, hbm_chip)
        )["per_op"]
        assert verify_per_op.hbm_us == pytest.approx(
            expected_verify_hbm_us, abs=us_rounding_bound
        )
        hbm_us_by_spec[verify_spec_tokens] = verify_per_op.hbm_us

    within_block_act_delta_us = (
        4
        * 1
        * num_layers
        * verify_batch
        * (spec_count_seven - spec_count_three)
        * hidden_size
        * constants.BF16_BYTES
        / hbm_bandwidth
    ) * 1e6
    assert (
        hbm_us_by_spec[spec_count_seven] - hbm_us_by_spec[spec_count_three]
    ) == pytest.approx(within_block_act_delta_us, abs=us_rounding_bound)
    cross_block_gather_plus_act_us = (
        (
            (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
            * verify_batch
            * selected_pages
            * msa_page_bytes
            + 4 * 1 * num_layers * verify_batch * hidden_size * constants.BF16_BYTES
        )
        / hbm_bandwidth
    ) * 1e6
    assert (
        hbm_us_by_spec[spec_count_eight] - hbm_us_by_spec[spec_count_seven]
    ) == pytest.approx(cross_block_gather_plus_act_us, abs=us_rounding_bound)


def test_msa_homogeneous_owners_align_at_block_granularity_without_1token_pad() -> None:
    """Verify 128-token MSA int4 pages scale headers without 1-token padding."""
    tpu7x_chip = make_chip()
    tile_tokens = constants.ATTN_TILE_TOKENS
    head_dim = 128
    num_layers = 4
    batch_size = 8
    context_low = 1024
    context_high = 65536
    delta_pages = (
        batch_size * num_layers * (context_high - context_low)
    ) // tile_tokens
    # Each hbm_used_gb rounds to verdict.ROUND_GB_DECIMALS (3), so a difference
    # is within 10 ** -ROUND_GB_DECIMALS GB; unpadded drops 0.0655 GB / 0.0737 GB.
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    for kv_head_count in (1, 2, 4):
        explicit_kv_profile = make_profile(
            f"msa-128-kv-g{kv_head_count}",
            num_layers=num_layers,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=kv_head_count,
            head_dim=head_dim,
            kv_dtype="int4_per_token_head",
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
                kv_owners=tuple(
                    make_cache_owner(
                        layer=layer_index,
                        record_tokens=float(tile_tokens),
                        record_elems=tile_tokens * 2 * head_dim,
                        elem_bytes=None,
                        record_overhead_bytes=0.0,
                        replication="kv_head_group",
                        users=(layer_index,),
                    )
                    for layer_index in range(num_layers)
                ),
            ),
        )
        workload_low = make_workload(
            "decode", batch=batch_size, tp=1, dcp=1, context=context_low
        )
        workload_high = replace(workload_low, context=context_high)
        delta_gb = (
            advisor.advise(explicit_kv_profile, workload_high, tpu7x_chip).hbm_used_gb
            - advisor.advise(explicit_kv_profile, workload_low, tpu7x_chip).hbm_used_gb
        )
        expected_kv_page_bytes = (
            tile_tokens * 2 * head_dim * 0.5 * kv_head_count
            + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
        )
        assert expected_kv_page_bytes % constants.HBM_CACHELINE_BYTES == 0
        expected_delta_gb = (delta_pages * expected_kv_page_bytes) / BYTES_PER_GB
        assert gb_rounding_bound <= 0.01 * expected_delta_gb
        assert delta_gb == pytest.approx(expected_delta_gb, abs=gb_rounding_bound)

    index_dim = 128
    explicit_combined_profile = make_profile(
        "msa-128-kv-plus-index",
        num_layers=num_layers,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=1,
        head_dim=head_dim,
        kv_dtype="int4_per_token_head",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=2048,
            index_heads=4,
            index_dim=index_dim,
            kv_owners=tuple(
                make_cache_owner(
                    layer=layer_index,
                    record_tokens=float(tile_tokens),
                    record_elems=tile_tokens * 2 * head_dim,
                    elem_bytes=None,
                    record_overhead_bytes=0.0,
                    replication="kv_head_group",
                    users=(layer_index,),
                )
                for layer_index in range(num_layers)
            ),
            index_owners=tuple(
                make_cache_owner(
                    layer=layer_index,
                    record_tokens=float(tile_tokens),
                    record_elems=tile_tokens * index_dim,
                    elem_bytes=None,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(layer_index,),
                )
                for layer_index in range(num_layers)
            ),
        ),
    )
    combined_delta_gb = (
        advisor.advise(
            explicit_combined_profile,
            make_workload(
                "decode", batch=batch_size, tp=1, dcp=1, context=context_high
            ),
            tpu7x_chip,
        ).hbm_used_gb
        - advisor.advise(
            explicit_combined_profile,
            make_workload("decode", batch=batch_size, tp=1, dcp=1, context=context_low),
            tpu7x_chip,
        ).hbm_used_gb
    )
    expected_kv_g1_page_bytes = (
        tile_tokens * 2 * head_dim * 0.5
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    expected_index_page_bytes = (
        tile_tokens * index_dim * 0.5
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES * tile_tokens
    )
    expected_combined_delta_gb = (
        delta_pages * (expected_kv_g1_page_bytes + expected_index_page_bytes)
    ) / BYTES_PER_GB
    assert gb_rounding_bound <= 0.01 * expected_combined_delta_gb
    assert combined_delta_gb == pytest.approx(
        expected_combined_delta_gb, abs=gb_rounding_bound
    )


def test_msa_homogeneous_gather_scales_linearly_with_batch() -> None:
    """Verify homogeneous MSA int4 gather matches HBM bytes and batch linearity."""
    tpu7x_chip = make_chip()
    hbm_chip = make_chip("hbm")
    tile_tokens = constants.ATTN_TILE_TOKENS
    head_dim = 128
    index_dim = 128
    batch_size = 8
    hidden_size = 2048
    num_attention_heads = 16
    select_tokens = 2048
    context_tokens = 8192
    expected_kv_g1_page_bytes = (
        tile_tokens * 2 * head_dim * 0.5
        + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    homogeneous_msa_profile = make_profile(
        "msa-homogeneous-block-granularity",
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="int4_per_token_head",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=select_tokens,
            index_heads=4,
            index_kv_heads=1,
            index_dim=index_dim,
        ),
    )
    gather_workload = make_workload(
        "decode",
        batch=batch_size,
        tp=1,
        dcp=1,
        context=context_tokens,
        dispatch_regime="zero_floor",
    )
    selected_pages = select_tokens / tile_tokens
    expected_kv_gather_bytes = batch_size * selected_pages * expected_kv_g1_page_bytes
    expected_index_read_bytes = (
        batch_size
        * context_tokens
        * (index_dim * 0.5 + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES)
    )
    expected_dsa_act_bytes = (
        constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES * batch_size * context_tokens
        + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * expected_kv_gather_bytes
    )
    expected_weight_bytes = (
        2 * (num_attention_heads * head_dim + 1 * head_dim) * hidden_size
        + (4 + 1) * index_dim * hidden_size
    ) * constants.DTYPE_BYTES["fp8"]
    expected_base_act_bytes = (
        4 * 1 * 1 * batch_size * hidden_size * constants.BF16_BYTES
    )
    expected_hbm_us = round(
        (
            (
                expected_weight_bytes
                + expected_kv_gather_bytes
                + expected_index_read_bytes
                + expected_base_act_bytes
                + expected_dsa_act_bytes
            )
            / tpu7x_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        2,
    )
    homogeneous_per_op = scope_map(
        advisor.evaluate_scopes(homogeneous_msa_profile, gather_workload, hbm_chip)
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert homogeneous_per_op.hbm_us == pytest.approx(
        expected_hbm_us, abs=us_rounding_bound
    )
    doubled_gather_per_op = scope_map(
        advisor.evaluate_scopes(
            homogeneous_msa_profile,
            replace(gather_workload, batch=2 * batch_size),
            hbm_chip,
        )
    )["per_op"]
    # 2 * batch_8 - batch_16 cancels batch-linear terms; 3 half-units enter.
    assert (
        2.0 * homogeneous_per_op.hbm_us - doubled_gather_per_op.hbm_us
    ) == pytest.approx(
        (expected_weight_bytes / tpu7x_chip.hbm_bw_bytes_per_s) * 1e6,
        abs=3.0 * ROUND_HALF_UNIT_US,
    )


def test_pcp_sharding_on_qsa_prefill() -> None:
    """Verify PCP shards KV/index resident and index reads without double-dividing."""
    tpu7x_chip = make_chip()
    hbm_chip = make_chip("hbm")
    mxu_chip = make_chip("mxu")
    num_layers, hidden_size, num_attention_heads, num_kv_heads, head_dim = (
        2,
        2048,
        16,
        4,
        128,
    )
    select_tokens, index_heads, index_kv_heads, index_dim, compress_ratio = (
        2048,
        4,
        1,
        128,
        4,
    )
    qsa_profile = make_profile(
        "qsa-pcp-sharding",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="qsa",
            window_tokens=0,
            select_tokens=select_tokens,
            index_heads=index_heads,
            index_kv_heads=index_kv_heads,
            index_dim=index_dim,
            index_compress_ratio=compress_ratio,
        ),
    )
    pcp_degree, pcp_hbm_batch, isl_low, isl_high = 4, 32, 1024, 16384
    # Each hbm_used_gb rounds to verdict.ROUND_GB_DECIMALS (3), so a difference
    # is within 10 ** -ROUND_GB_DECIMALS GB; missing PCP resident sharding leaves
    # pcp=4 unsharded (0.8493 GB above expected).
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    expected_token_bytes = (
        2 * num_kv_heads * head_dim * constants.DTYPE_BYTES["fp8"]
        + index_dim * constants.FP32_BYTES / compress_ratio
    )
    expected_pcp1_delta_gb = (
        pcp_hbm_batch * num_layers * (isl_high - isl_low) * expected_token_bytes
    ) / BYTES_PER_GB

    prefill_isl = 8192
    unbounded_attn_tokens = (prefill_isl + 1) / 2.0
    attn_params = (
        2 * (num_attention_heads * head_dim + num_kv_heads * head_dim) * hidden_size
    )
    indexer_key_weight_params = (index_heads + index_kv_heads) * index_dim * hidden_size
    attn_weight_bytes = num_layers * attn_params * constants.DTYPE_BYTES["fp8"]
    indexer_key_weight_bytes = (
        num_layers * indexer_key_weight_params * constants.BF16_BYTES
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    compute_us_by_pcp: dict[int, float] = {}
    for current_pcp in (1, pcp_degree):
        hbm_delta_gb = (
            advisor.advise(
                qsa_profile,
                make_workload(
                    "prefill", batch=pcp_hbm_batch, isl=isl_high, tp=1, pcp=current_pcp
                ),
                tpu7x_chip,
            ).hbm_used_gb
            - advisor.advise(
                qsa_profile,
                make_workload(
                    "prefill", batch=pcp_hbm_batch, isl=isl_low, tp=1, pcp=current_pcp
                ),
                tpu7x_chip,
            ).hbm_used_gb
        )
        expected_delta_gb = expected_pcp1_delta_gb / float(current_pcp)
        assert gb_rounding_bound <= 0.01 * expected_delta_gb
        assert hbm_delta_gb == pytest.approx(expected_delta_gb, abs=gb_rounding_bound)

        active_tokens = prefill_isl // current_pcp
        gather_blocks = math.ceil(active_tokens / constants.ATTN_TILE_TOKENS)
        workload = make_workload(
            "prefill",
            batch=1,
            isl=prefill_isl,
            tp=1,
            pcp=current_pcp,
            dispatch_regime="zero_floor",
        )
        index_read_bytes = (
            num_layers
            * ((unbounded_attn_tokens / compress_ratio) / current_pcp)
            * (index_dim * constants.FP32_BYTES)
        )
        kv_gather_bytes = (
            num_layers
            * gather_blocks
            * select_tokens
            * (num_kv_heads * 2 * head_dim * 1.0)
        )
        # Indexer scores compressed records (1 / compress_ratio) over unbounded ctx.
        dsa_act_bytes = (
            constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * num_layers
            * active_tokens
            * (unbounded_attn_tokens / compress_ratio)
            + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_gather_bytes
        )
        base_act_bytes = (
            4 * 1 * num_layers * active_tokens * hidden_size * constants.BF16_BYTES
        )
        expected_hbm_us = round(
            (
                (
                    attn_weight_bytes
                    + indexer_key_weight_bytes
                    + index_read_bytes
                    + kv_gather_bytes
                    + base_act_bytes
                    + dsa_act_bytes
                )
                / tpu7x_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        hbm_per_op = scope_map(
            advisor.evaluate_scopes(qsa_profile, workload, hbm_chip)
        )["per_op"]
        assert hbm_per_op.hbm_us == pytest.approx(
            expected_hbm_us, abs=us_rounding_bound
        )

        flops_kv = (
            2.0
            * num_layers
            * float(select_tokens)
            * 2.0
            * active_tokens
            * (num_attention_heads * head_dim)
        )
        flops_indexer = (
            num_layers
            * 2.0
            * active_tokens
            * index_heads
            * index_dim
            * (unbounded_attn_tokens / compress_ratio)
        )
        total_flops = (
            2.0
            * active_tokens
            * (num_layers * attn_params + num_layers * indexer_key_weight_params)
            + flops_kv
            + flops_indexer
        )
        expected_compute_us = round((total_flops / mxu_chip.fp8_flops_per_s) * 1e6, 2)
        mxu_per_op = scope_map(
            advisor.evaluate_scopes(qsa_profile, workload, mxu_chip)
        )["per_op"]
        assert mxu_per_op.compute_us == pytest.approx(
            expected_compute_us, abs=us_rounding_bound
        )
        compute_us_by_pcp[current_pcp] = mxu_per_op.compute_us

    assert compute_us_by_pcp[1] == pytest.approx(
        pcp_degree * compute_us_by_pcp[pcp_degree],
        abs=float(pcp_degree + 1) * ROUND_HALF_UNIT_US,
    )


def _assert_qsa_replicated_indexer_tp_sharding(tpu7x_chip: specs.ChipSpec) -> None:
    """Verify QSA keeps indexer projections replicated across TP while sharding GQA."""
    qsa_tp_degree = 4
    qsa_layers = 2
    qsa_hidden = 2048
    qsa_attn_heads = 16
    qsa_kv_heads = 4
    qsa_head_dim = 128
    qsa_idx_heads = 4
    qsa_idx_kv_heads = 1
    qsa_idx_dim = 128
    qsa_profile = make_profile(
        "qsa-replicated-tp-check",
        num_layers=qsa_layers,
        hidden_size=qsa_hidden,
        num_attention_heads=qsa_attn_heads,
        num_kv_heads=qsa_kv_heads,
        head_dim=qsa_head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="qsa",
            window_tokens=0,
            select_tokens=512,
            index_heads=qsa_idx_heads,
            index_kv_heads=qsa_idx_kv_heads,
            index_dim=qsa_idx_dim,
            index_compress_ratio=4,
        ),
    )
    qsa_local_attn_params = (
        qsa_hidden
        * 2
        * (
            (qsa_attn_heads // qsa_tp_degree) * qsa_head_dim
            + (qsa_kv_heads // qsa_tp_degree) * qsa_head_dim
        )
    )
    qsa_unsharded_idx_kw_params = (
        (qsa_idx_heads + qsa_idx_kv_heads) * qsa_idx_dim * qsa_hidden
    )
    expected_qsa_weight_gb = round(
        (
            qsa_layers * qsa_local_attn_params * constants.DTYPE_BYTES["fp8"]
            + qsa_layers * qsa_unsharded_idx_kw_params * constants.BF16_BYTES
        )
        / BYTES_PER_GB,
        4,
    )
    # ScopeEstimate.step_weight_gb rounds weight totals to 4 decimals; two terms enter.
    step_weight_gb_rounding_bound = 2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    qsa_per_op = scope_map(
        advisor.evaluate_scopes(
            qsa_profile,
            make_workload("decode", batch=4, tp=qsa_tp_degree, context=1024),
            tpu7x_chip,
        )
    )["per_op"]
    assert qsa_per_op.step_weight_gb == pytest.approx(
        expected_qsa_weight_gb, abs=step_weight_gb_rounding_bound
    )
    qsa_tp1_per_op = scope_map(
        advisor.evaluate_scopes(
            qsa_profile,
            make_workload("decode", batch=4, tp=1, context=1024),
            tpu7x_chip,
        )
    )["per_op"]
    expected_qsa_tp_saved_weight_gb = (
        qsa_layers
        * (qsa_tp_degree - 1)
        / qsa_tp_degree
        * qsa_hidden
        * 2
        * (qsa_attn_heads * qsa_head_dim + qsa_kv_heads * qsa_head_dim)
        * constants.DTYPE_BYTES["fp8"]
    ) / BYTES_PER_GB
    assert (qsa_tp1_per_op.step_weight_gb - qsa_per_op.step_weight_gb) == pytest.approx(
        expected_qsa_tp_saved_weight_gb, abs=step_weight_gb_rounding_bound
    )


def test_sparse_attn_scales_kv_and_indexer_with_pcp_and_kind_tp_sharding() -> None:
    """Verify PCP sharding splits resident/read vs gather and matches kind TP."""
    tpu7x_chip = make_chip()
    mxu_chip = make_chip("mxu")
    _assert_qsa_replicated_indexer_tp_sharding(tpu7x_chip)

    msa_tp_degree = 4
    msa_hidden = 512
    msa_attn_heads = 16
    msa_kv_heads = 4
    msa_head_dim = 128
    msa_select_tokens = 512
    msa_idx_heads = 4
    msa_idx_kv_heads = 1
    msa_idx_dim = 128
    msa_batch = 64
    msa_context = 131072
    msa_profile = make_profile(
        "msa-tp-sharded-score",
        num_layers=1,
        hidden_size=msa_hidden,
        num_attention_heads=msa_attn_heads,
        num_kv_heads=msa_kv_heads,
        head_dim=msa_head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        dcp_span="tp_group",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=msa_select_tokens,
            index_heads=msa_idx_heads,
            index_kv_heads=msa_idx_kv_heads,
            index_dim=msa_idx_dim,
        ),
    )
    msa_local_q_dim = (msa_attn_heads // msa_tp_degree) * msa_head_dim
    msa_local_attn_params = msa_hidden * 2 * (msa_local_q_dim + 1 * msa_head_dim)
    msa_local_idx_heads = math.ceil(msa_idx_heads / msa_tp_degree)
    msa_local_idx_q_params = (
        (msa_local_idx_heads + msa_idx_kv_heads) * msa_idx_dim * msa_hidden
    )
    msa_flops_kv = 2.0 * float(msa_select_tokens) * 2.0 * msa_batch * msa_local_q_dim
    msa_flops_idx = 2.0 * msa_batch * msa_local_idx_heads * msa_idx_dim * msa_context
    msa_total_flops = (
        2.0 * msa_batch * (msa_local_attn_params + msa_local_idx_q_params)
        + msa_flops_kv
        + msa_flops_idx
    )
    expected_msa_compute_us = round(
        (msa_total_flops / mxu_chip.fp8_flops_per_s) * 1e6, 2
    )
    msa_workload_tp4 = make_workload(
        "decode",
        batch=msa_batch,
        tp=msa_tp_degree,
        context=msa_context,
        dispatch_regime="zero_floor",
    )
    msa_per_op = scope_map(
        advisor.evaluate_scopes(msa_profile, msa_workload_tp4, mxu_chip)
    )["per_op"]
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert msa_per_op.compute_us == pytest.approx(
        expected_msa_compute_us, abs=us_rounding_bound
    )
    msa_tp1_attn_params = (
        msa_hidden * 2 * (msa_attn_heads * msa_head_dim + msa_kv_heads * msa_head_dim)
    )
    msa_tp1_idx_params = (msa_idx_heads + msa_idx_kv_heads) * msa_idx_dim * msa_hidden
    msa_tp1_flops = (
        2.0 * msa_batch * (msa_tp1_attn_params + msa_tp1_idx_params)
        + 2.0
        * float(msa_select_tokens)
        * 2.0
        * msa_batch
        * msa_attn_heads
        * msa_head_dim
        + 2.0 * msa_batch * msa_idx_heads * msa_idx_dim * msa_context
    )
    expected_msa_tp1_compute_us = round(
        (msa_tp1_flops / mxu_chip.fp8_flops_per_s) * 1e6, 2
    )
    msa_tp1_per_op = scope_map(
        advisor.evaluate_scopes(msa_profile, replace(msa_workload_tp4, tp=1), mxu_chip)
    )["per_op"]
    assert msa_tp1_per_op.compute_us == pytest.approx(
        expected_msa_tp1_compute_us, abs=us_rounding_bound
    )


def test_csa_indexer_tp_sharding() -> None:
    """Verify CSA indexer shards q/weights_proj/scoring while keeping wk unsharded."""
    tpu7x_chip = make_chip()
    mxu_chip = make_chip("mxu")
    csa_layers = 12
    csa_linear_layers = 4
    csa_attn_layers = csa_layers - csa_linear_layers
    csa_hidden = 2048
    csa_attn_heads = 32
    csa_kv_heads = 8
    csa_head_dim = 128
    csa_index_heads = 32
    csa_index_dim = 128
    csa_batch = 64
    csa_context = 131072
    shared_owner_span = 2
    # Keep len(csa_index_owners) < csa_attn_layers so owner/layer ratio != 1.0.
    csa_index_owners = tuple(
        make_cache_owner(
            layer=layer_index,
            record_tokens=1.0,
            record_elems=csa_index_dim,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=(layer_index, layer_index + 1),
        )
        for layer_index in range(0, csa_attn_layers, shared_owner_span)
    )
    assert len(csa_index_owners) < csa_attn_layers
    csa_kv_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=csa_head_dim,
            elem_bytes=1.0,
            replication="per_rank",
            users=tuple(range(csa_attn_layers)),
        ),
    )
    csa_with_indexer = make_profile(
        "csa-with-indexer",
        num_layers=csa_layers,
        num_linear_layers=csa_linear_layers,
        linear_key_heads=16,
        linear_value_heads=32,
        hidden_size=csa_hidden,
        num_attention_heads=csa_attn_heads,
        num_kv_heads=csa_kv_heads,
        head_dim=csa_head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            select_tokens=512,
            index_heads=csa_index_heads,
            index_dim=csa_index_dim,
            kv_owners=csa_kv_owners,
            index_owners=csa_index_owners,
        ),
    )
    csa_without_indexer = make_profile(
        "csa-no-indexer",
        num_layers=csa_layers,
        num_linear_layers=csa_linear_layers,
        linear_key_heads=16,
        linear_value_heads=32,
        hidden_size=csa_hidden,
        num_attention_heads=csa_attn_heads,
        num_kv_heads=csa_kv_heads,
        head_dim=csa_head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="csa", window_tokens=0, select_tokens=512, kv_owners=csa_kv_owners
        ),
    )
    expected_unsharded_index_params = (
        csa_attn_layers * csa_index_heads * csa_index_dim * csa_hidden
        + len(csa_index_owners) * (csa_index_dim + csa_index_heads) * csa_hidden
    )
    assert (
        roofline.compute_decoder_param_count(csa_with_indexer)
        - roofline.compute_decoder_param_count(csa_without_indexer)
        == expected_unsharded_index_params
    )

    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    # Base weight reading contributes 1 half-unit; expected and observed each add 1.
    weight_rounding_bound = 3.0 * ROUND_HALF_UNIT_WEIGHT_GB
    weight_delta_by_tp: dict[int, float] = {}
    compute_delta_by_tp: dict[int, float] = {}
    tp_one = 1
    tp_eight = 8
    for csa_tp_degree in (tp_one, tp_eight):
        csa_workload = make_workload(
            "decode",
            batch=csa_batch,
            tp=csa_tp_degree,
            context=csa_context,
            dispatch_regime="zero_floor",
        )
        csa_base_weight_gb = scope_map(
            advisor.evaluate_scopes(csa_without_indexer, csa_workload, tpu7x_chip)
        )["per_op"].step_weight_gb
        csa_base_weight_bytes = csa_base_weight_gb * BYTES_PER_GB
        csa_sharded_query_params = (
            csa_attn_layers
            * math.ceil(csa_index_heads * csa_index_dim / csa_tp_degree)
            * csa_hidden
        )
        csa_sharded_key_weight_params = (
            csa_attn_layers
            * (len(csa_index_owners) / csa_attn_layers)
            * csa_hidden
            * (csa_index_dim + math.ceil(csa_index_heads / csa_tp_degree))
        )
        expected_csa_weight_gb = round(
            (
                csa_base_weight_bytes
                + csa_sharded_query_params * constants.DTYPE_BYTES["fp8"]
                + csa_sharded_key_weight_params * constants.BF16_BYTES
            )
            / BYTES_PER_GB,
            4,
        )
        csa_with_index_weight_gb = scope_map(
            advisor.evaluate_scopes(csa_with_indexer, csa_workload, tpu7x_chip)
        )["per_op"].step_weight_gb
        assert csa_with_index_weight_gb == pytest.approx(
            expected_csa_weight_gb, abs=weight_rounding_bound
        )

        csa_base_compute_us = scope_map(
            advisor.evaluate_scopes(csa_without_indexer, csa_workload, mxu_chip)
        )["per_op"].compute_us
        csa_index_proj_flops = (
            2.0 * csa_batch * (csa_sharded_query_params + csa_sharded_key_weight_params)
        )
        # Every user attention layer scores against its owner's shared K cache.
        csa_scoring_user_layers = sum(len(owner.users) for owner in csa_index_owners)
        csa_index_score_flops = (
            csa_scoring_user_layers
            * 2.0
            * csa_batch
            * math.ceil(csa_index_heads / csa_tp_degree)
            * csa_index_dim
            * csa_context
        )
        expected_csa_delta_compute_us = (
            (csa_index_proj_flops + csa_index_score_flops) / mxu_chip.fp8_flops_per_s
        ) * 1e6
        csa_with_index_compute_us = scope_map(
            advisor.evaluate_scopes(csa_with_indexer, csa_workload, mxu_chip)
        )["per_op"].compute_us
        compute_delta_us = csa_with_index_compute_us - csa_base_compute_us
        assert compute_delta_us == pytest.approx(
            expected_csa_delta_compute_us, abs=us_rounding_bound
        )
        weight_delta_by_tp[csa_tp_degree] = (
            csa_with_index_weight_gb - csa_base_weight_gb
        )
        compute_delta_by_tp[csa_tp_degree] = compute_delta_us

    assert weight_delta_by_tp[tp_one] > weight_delta_by_tp[tp_eight]
    assert compute_delta_by_tp[tp_one] > compute_delta_by_tp[tp_eight]


def _assert_ced_multi_request_and_unsupported_kinds(
    ced_profile: models.ModelProfile,
    chips: tuple[specs.ChipSpec, specs.ChipSpec],
    ced_geometry: tuple[int, int, int],
    prefill_isl: int,
    us_rounding_bound: float,
) -> None:
    """Verify multi-request CED, mixed scaling, and QSA/MSA CED rejection."""
    mxu_chip, zero_latency_chip = chips
    num_layers, ced_boundary, window_tokens = ced_geometry
    multi_req_isl = 1024
    multi_req_batch = 4
    expected_multi_req_scale = (
        ced_boundary * multi_req_isl + (num_layers - ced_boundary) * window_tokens
    ) / (num_layers * multi_req_isl)
    multi_req_full_workload = make_workload(
        "prefill",
        execution="full",
        batch=multi_req_batch,
        isl=multi_req_isl,
        tp=1,
        dp=1,
        ep=1,
        dispatch_regime="zero_floor",
    )
    multi_req_ced_workload = replace(multi_req_full_workload, execution="ced")
    multi_req_full_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, multi_req_full_workload, mxu_chip)
    )["per_op"]
    multi_req_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, multi_req_ced_workload, mxu_chip)
    )["per_op"]
    assert multi_req_ced_per_op.compute_us == pytest.approx(
        expected_multi_req_scale * multi_req_full_per_op.compute_us,
        abs=us_rounding_bound,
    )

    for unsupported_kind in ("qsa", "msa"):
        with pytest.raises(
            errors.MegakernelConfigError,
            match="ced_boundary > 0 is not supported for sparse_attn",
        ):
            models.finalize_model_profile(
                replace(
                    ced_profile,
                    name=f"ced-{unsupported_kind}-rejected",
                    num_moe_layers=0,
                    sparse_attn=make_sparse_spec(
                        kind=unsupported_kind,
                        window_tokens=window_tokens,
                        select_tokens=0,
                    ),
                )
            )
    mixed_chunk = 1024
    mixed_full = make_workload(
        "mixed",
        execution="full",
        batch=1,
        chunk_size=mixed_chunk,
        isl=prefill_isl,
        tp=4,
        dp=1,
        ep=1,
        dcp=1,
        dispatch_regime="zero_floor",
    )
    mixed_ced = replace(mixed_full, execution="ced")
    mixed_active = 1 + mixed_chunk
    mixed_dec_rows = mixed_chunk * (window_tokens / prefill_isl)
    expected_mixed_ced_scale = (
        ced_boundary * mixed_active + (num_layers - ced_boundary) * (1 + mixed_dec_rows)
    ) / (num_layers * mixed_active)
    mixed_full_scope = scope_map(
        advisor.evaluate_scopes(ced_profile, mixed_full, zero_latency_chip)
    )["per_op"]
    mixed_ced_scope = scope_map(
        advisor.evaluate_scopes(ced_profile, mixed_ced, zero_latency_chip)
    )["per_op"]
    assert mixed_ced_scope.comm_us == pytest.approx(
        expected_mixed_ced_scale * mixed_full_scope.comm_us, abs=us_rounding_bound
    )


def test_ced_scales_collectives_activations_vpu_and_multi_request_prefill() -> None:
    """Verify CED scales AR/A2A collectives, activations, vector ops, and tails."""
    tpu7x_chip = make_chip()
    zero_latency_chip = make_chip(
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    vpu_chip = make_chip("vpu")
    mxu_chip = make_chip("mxu")

    num_layers = 40
    ced_boundary = 20
    window_tokens = 128
    prefill_isl = 4096
    expected_ced_scale = (
        ced_boundary * prefill_isl + (num_layers - ced_boundary) * window_tokens
    ) / (num_layers * prefill_isl)
    ced_profile = make_profile(
        "ced-full-scaling-test",
        num_layers=num_layers,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=4096,
        moe_intermediate_size=1024,
        num_experts=16,
        top_k=2,
        num_moe_layers=num_layers,
        weight_dtype="bf16",
        expert_dtype="bf16",
        ced_boundary=ced_boundary,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=window_tokens,
            window_bytes_per_token=float(2 * 4 * 128 * constants.BF16_BYTES),
            select_tokens=0,
        ),
    )

    act_full_workload = make_workload(
        "prefill",
        execution="full",
        batch=1,
        isl=prefill_isl,
        tp=1,
        dp=1,
        ep=1,
        vmem_budget_mib=16.0,
        dispatch_regime="zero_floor",
    )
    act_ced_workload = replace(act_full_workload, execution="ced")
    act_full_scopes = scope_map(
        advisor.evaluate_scopes(ced_profile, act_full_workload, tpu7x_chip)
    )
    act_ced_scopes = scope_map(
        advisor.evaluate_scopes(ced_profile, act_ced_workload, tpu7x_chip)
    )
    # ScopeEstimate.act_hbm_mb rounds to 3 decimals; scaling adds <= 2 half-units.
    act_hbm_mb_decimals = 3
    act_hbm_mb_half_unit = 0.5 * 10.0 ** (-act_hbm_mb_decimals)
    act_hbm_mb_rounding_bound = (1.0 + expected_ced_scale) * act_hbm_mb_half_unit
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert act_ced_scopes["per_op"].act_hbm_mb == pytest.approx(
        expected_ced_scale * act_full_scopes["per_op"].act_hbm_mb,
        abs=act_hbm_mb_rounding_bound,
    )
    assert act_ced_scopes["layer_group"].act_hbm_mb == pytest.approx(
        expected_ced_scale * act_full_scopes["layer_group"].act_hbm_mb,
        abs=act_hbm_mb_rounding_bound,
    )

    all_reduce_full_workload = make_workload(
        "prefill",
        execution="full",
        batch=1,
        isl=prefill_isl,
        tp=8,
        dp=1,
        ep=8,
        dispatch_regime="zero_floor",
    )
    all_reduce_ced_workload = replace(all_reduce_full_workload, execution="ced")
    all_reduce_full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_profile, all_reduce_full_workload, zero_latency_chip
        )
    )["per_op"]
    all_reduce_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, all_reduce_ced_workload, zero_latency_chip)
    )["per_op"]
    assert all_reduce_ced_per_op.comm_us == pytest.approx(
        expected_ced_scale * all_reduce_full_per_op.comm_us, abs=us_rounding_bound
    )

    all_to_all_full_workload = make_workload(
        "prefill",
        execution="full",
        batch=8,
        isl=prefill_isl,
        tp=1,
        dp=8,
        ep=8,
        dispatch_regime="zero_floor",
    )
    all_to_all_ced_workload = replace(all_to_all_full_workload, execution="ced")
    all_to_all_full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_profile, all_to_all_full_workload, zero_latency_chip
        )
    )["per_op"]
    all_to_all_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, all_to_all_ced_workload, zero_latency_chip)
    )["per_op"]
    assert all_to_all_ced_per_op.comm_us == pytest.approx(
        expected_ced_scale * all_to_all_full_per_op.comm_us, abs=us_rounding_bound
    )

    vpu_full_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, act_full_workload, vpu_chip)
    )["per_op"]
    vpu_ced_per_op = scope_map(
        advisor.evaluate_scopes(ced_profile, act_ced_workload, vpu_chip)
    )["per_op"]
    assert vpu_ced_per_op.compute_us == pytest.approx(
        expected_ced_scale * vpu_full_per_op.compute_us, abs=us_rounding_bound
    )
    _assert_ced_multi_request_and_unsupported_kinds(
        ced_profile,
        (mxu_chip, zero_latency_chip),
        (num_layers, ced_boundary, window_tokens),
        prefill_isl,
        us_rounding_bound,
    )


def test_csa_kv_dtype_override_and_mla_4bit_kv_rejection() -> None:
    """Verify CSA kv_dtype overrides and MLA or invalid-head-dim 4-bit KV rejection."""
    csa_hf_config = make_hf_config("csa", num_layers=8)
    csa_fp8_profile = models.parse_hf_config_profile(
        csa_hf_config, name="csa-kv-override"
    )
    assert csa_fp8_profile.sparse_attn is not None
    assert all(
        owner.elem_bytes is None for owner in csa_fp8_profile.sparse_attn.kv_owners
    )
    assert all(
        owner.elem_bytes == 1.0 for owner in csa_fp8_profile.sparse_attn.index_owners
    )

    tpu7x_chip = make_chip()
    batch_size = 8
    context_low = 1024
    context_high = 32768
    delta_tokens = batch_size * (context_high - context_low)
    workload_low = make_workload("decode", batch=batch_size, tp=1, context=context_low)

    kv_record_elems = 2 * 4 * 128
    index_record_elems = 128
    record_overhead = float(constants.WORD_ALIGN_BYTES)
    index_bytes_per_token = (index_record_elems * 1.0 + record_overhead) / 2.0 + (
        index_record_elems * 1.0 + record_overhead
    ) / 1.0
    expected_slopes_by_dtype = {
        "fp8": (
            (kv_record_elems * 1.0 + record_overhead) / 2.0
            + (kv_record_elems * 1.0 + record_overhead) / 1.0
            + index_bytes_per_token
        ),
        "bf16": (
            (kv_record_elems * 2.0 + record_overhead) / 2.0
            + (kv_record_elems * 2.0 + record_overhead) / 1.0
            + index_bytes_per_token
        ),
        "int4_per_token_head": (
            (
                kv_record_elems * 0.5
                + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * 1.0
                + record_overhead
            )
            / 2.0
            + (
                kv_record_elems * 0.5
                + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * 1.0
                + record_overhead
            )
            / 1.0
            + index_bytes_per_token
        ),
    }
    # Two rounded hbm_used_gb terms (each +-0.5 * 10^-ROUND_GB_DECIMALS) enter
    # measured_slope, giving +-10^-ROUND_GB_DECIMALS * BYTES_PER_GB / delta_tokens.
    slope_rounding_bound = (
        10.0 ** (-verdict.ROUND_GB_DECIMALS) * BYTES_PER_GB
    ) / delta_tokens
    for kv_dtype_name, expected_slope in expected_slopes_by_dtype.items():
        overridden_profile = advisor.resolve_model_profile(
            csa_fp8_profile, kv_dtype=kv_dtype_name
        )
        measured_slope = (
            measure_kv_context_delta_gb(
                overridden_profile, workload_low, context_high, tpu7x_chip
            )
            * BYTES_PER_GB
            / delta_tokens
        )
        assert measured_slope == pytest.approx(expected_slope, abs=slope_rounding_bound)

    mla_base_profile = make_profile(
        "mla-4bit-rejection",
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
    )
    validation_workload = make_workload("decode", batch=8, tp=8, context=2048)
    for four_bit_dtype in sorted(constants.KV_ONLY_DTYPES):
        with pytest.raises(
            errors.MegakernelConfigError,
            match=r"does not support MLA \(kv_lora_rank=512\)",
        ):
            vmem.validate_advise_inputs(
                replace(mla_base_profile, kv_dtype=four_bit_dtype),
                validation_workload,
            )

    gqa_turboquant_base = make_profile(
        "gqa-turboquant-head-dim",
        finalize=False,
        num_layers=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype="turboquant_4bit_nc",
    )
    for invalid_head_dim in (64, 192):
        invalid_profile = models.finalize_model_profile(
            replace(gqa_turboquant_base, head_dim=invalid_head_dim)
        )
        with pytest.raises(
            errors.MegakernelConfigError,
            match="requires power-of-two head_dim >= 128",
        ):
            vmem.validate_advise_inputs(invalid_profile, validation_workload)
    for valid_head_dim in (128, 256):
        valid_profile = models.finalize_model_profile(
            replace(gqa_turboquant_base, head_dim=valid_head_dim)
        )
        vmem.validate_advise_inputs(valid_profile, validation_workload)


@pytest.mark.parametrize(
    ("build_invalid_spec", "expected_error_pattern"),
    [
        pytest.param(
            lambda: make_cache_owner(layer=-1),
            r"SparseCacheOwner\.layer must be >= 0",
            id="owner-layer_neg1",
        ),
        pytest.param(
            lambda: make_cache_owner(layer=0, record_tokens=0.0),
            r"SparseCacheOwner\.record_tokens must be in > 0",
            id="owner-record_tokens_zero",
        ),
        pytest.param(
            lambda: make_cache_owner(layer=0, record_elems=-1),
            r"SparseCacheOwner\.record_elems must be >= 0",
            id="owner-record_elems_neg1",
        ),
        pytest.param(
            lambda: make_sparse_spec(kind=cast("constants.SparseAttnKind", "invalid")),
            r"SparseAttnSpec\.kind must be one of",
            id="sparse_attn-kind_invalid",
        ),
        pytest.param(
            lambda: make_sparse_spec(kind="msa", window_tokens=-1),
            r"SparseAttnSpec\.window_tokens must be >= 0",
            id="sparse_attn-window_neg1",
        ),
    ],
)
def test_sparse_spec_post_init_rejects_invalid_fields(
    build_invalid_spec: Callable[[], object],
    expected_error_pattern: str,
) -> None:
    """Verify sparse spec dataclasses reject negative or invalid fields."""
    with pytest.raises(errors.MegakernelConfigError, match=expected_error_pattern):
        build_invalid_spec()


SPARSE_SPEC_NONNEG_TUPLE_BUILDERS: dict[str, Callable[[tuple[int, ...]], object]] = {
    "SparseCacheOwner.users": lambda val: make_cache_owner(layer=0, users=val),
    "SparseAttnSpec.window_layers": lambda val: make_sparse_spec(
        kind="msa", window_layers=val
    ),
}


@pytest.mark.parametrize(
    ("field_prefix", "bad_val", "message_suffix"),
    [
        pytest.param(
            field_prefix,
            bad_val,
            message_suffix,
            id=f"{field_prefix}-{val_label}",
        )
        for field_prefix in SPARSE_SPEC_NONNEG_TUPLE_BUILDERS
        for val_label, bad_val, message_suffix in (
            ("list", [0], r" must be a tuple of non-negative ints"),
            ("bool", (True,), r"\[0\] must be an integer"),
            ("float", (1.5,), r"\[0\] must be an integer"),
            ("neg", (-1,), r"\[0\] must be >= 0"),
        )
    ],
)
def test_sparse_spec_nonneg_int_tuple_fields_reject_malformed_values(
    field_prefix: str,
    bad_val: object,
    message_suffix: str,
) -> None:
    """Verify sparse layer-tuple fields reject non-tuples, non-ints, and negatives."""
    builder = SPARSE_SPEC_NONNEG_TUPLE_BUILDERS[field_prefix]
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"{re.escape(field_prefix)}{message_suffix}",
    ):
        builder(cast("tuple[int, ...]", bad_val))


def test_ced_zero_optout_oob_and_pcp_rejection() -> None:
    """Verify ced_boundary=0 opt-out, out-of-bounds rejection, and PCP rejection."""
    ced_zero_profile = models.parse_hf_config_profile(
        make_hf_config("csa", num_layers=40, ced_boundary=0),
        name="csa-ced-zero-optout",
    )
    assert ced_zero_profile.ced_boundary == 0
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match=r"ced_boundary \(40\) must lie in \[0, num_layers=40\)",
    ):
        models.parse_hf_config_profile(
            make_hf_config("csa", num_layers=40, ced_boundary=40),
            name="csa-ced-oob",
        )
    ced_enabled_profile = models.parse_hf_config_profile(
        make_hf_config("csa", num_layers=40, ced_boundary=20),
        name="csa-ced-explicit",
    )
    with pytest.raises(
        errors.MegakernelConfigError,
        match="execution='ced' does not support pcp > 1",
    ):
        vmem.validate_advise_inputs(
            ced_enabled_profile,
            make_workload("prefill", batch=1, isl=4096, tp=4, pcp=2, execution="ced"),
        )


def _assert_swa_zero_select_indexer_pricing(
    csa_swa_profile: models.ModelProfile,
    base_decode_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
    weight_bytes: float,
    per_op_base_act_bytes: float,
) -> None:
    """Verify SWA-only and indexed zero-select CSA window and index pricing."""
    sparse_spec = csa_swa_profile.sparse_attn
    assert sparse_spec is not None
    num_layers = csa_swa_profile.num_layers
    hidden_size = csa_swa_profile.hidden_size
    batch_size = base_decode_workload.batch
    window_tokens = sparse_spec.window_tokens
    full_window_read_bytes = (
        num_layers * batch_size * window_tokens * sparse_spec.window_bytes_per_token
    )
    indexer_heads = 4
    indexer_dim = 128

    swa_only_sparse = replace(
        sparse_spec,
        select_tokens=0,
        index_heads=indexer_heads,
        index_dim=indexer_dim,
        kv_owners=(),
        index_owners=(),
    )
    swa_only_profile = models.finalize_model_profile(
        replace(csa_swa_profile, name="swa-only-gated", sparse_attn=swa_only_sparse)
    )
    _assert_scope_hbm_and_act(
        scope_map(
            advisor.evaluate_scopes(swa_only_profile, base_decode_workload, hbm_chip)
        )["per_op"],
        per_op_base_act_bytes,
        weight_bytes + full_window_read_bytes + per_op_base_act_bytes,
        hbm_chip,
    )

    indexer_owner = make_cache_owner(
        layer=0,
        record_tokens=1.0,
        record_elems=indexer_dim,
        elem_bytes=1.0,
        replication="per_rank",
        users=(0, 1),
    )
    indexer_weight_bytes = (
        num_layers
        * (
            indexer_heads * indexer_dim * hidden_size
            + round((1.0 / num_layers) * hidden_size * (indexer_dim + indexer_heads))
        )
        * float(constants.BF16_BYTES)
    )
    indexer_read_bytes = (
        num_layers * batch_size * base_decode_workload.context * indexer_dim * 1.0
    )
    indexed_total_bytes = (
        weight_bytes
        + indexer_weight_bytes
        + full_window_read_bytes
        + indexer_read_bytes
        + per_op_base_act_bytes
    )
    for variant_name, variant_select in (
        ("swa-with-indexer-zero-select", 0),
        ("swa-with-indexer-positive-select-no-kv-owners", sparse_spec.select_tokens),
    ):
        indexed_profile = models.finalize_model_profile(
            replace(
                swa_only_profile,
                name=variant_name,
                sparse_attn=replace(
                    swa_only_sparse,
                    select_tokens=variant_select,
                    index_owners=(indexer_owner,),
                ),
            )
        )
        _assert_scope_hbm_and_act(
            scope_map(
                advisor.evaluate_scopes(indexed_profile, base_decode_workload, hbm_chip)
            )["per_op"],
            per_op_base_act_bytes,
            indexed_total_bytes,
            hbm_chip,
        )


def _build_csa_swa_single_price_fixture() -> tuple[
    advisor.ChipSpec,
    models.ModelProfile,
    specs.WorkloadSpec,
    float,
    float,
    float,
    float,
]:
    """Build deterministic CSA+SWA fixture and base byte totals for HBM assertions."""
    hbm_chip = make_chip("hbm")
    num_layers = 2
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    window_tokens = 128
    window_bytes_per_token = 512.0
    select_tokens = 256
    batch_size = 8
    kv_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * head_dim,
            elem_bytes=float(constants.BF16_BYTES),
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(0, 1),
        ),
    )
    csa_swa_profile = make_profile(
        "csa-swa-single-price",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=window_tokens,
            window_bytes_per_token=window_bytes_per_token,
            window_layers=(0, 1),
            select_tokens=select_tokens,
            index_heads=0,
            index_dim=0,
            kv_owners=kv_owners,
            index_owners=(),
            shared_kv_mqa=True,
        ),
    )
    base_decode_workload = make_workload(
        "decode",
        batch=batch_size,
        tp=1,
        dp=1,
        context=2048,
        dispatch_regime="zero_floor",
    )
    attn_params_per_layer = (
        2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    ) * hidden_size
    weight_bytes = num_layers * attn_params_per_layer * float(constants.BF16_BYTES)
    whole_step_act_bytes = 2.0 * batch_size * hidden_size * float(constants.BF16_BYTES)
    per_op_base_act_bytes = (
        4.0 * num_layers * batch_size * hidden_size * float(constants.BF16_BYTES)
    )
    return (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        window_bytes_per_token,
        weight_bytes,
        whole_step_act_bytes,
        per_op_base_act_bytes,
    )


@pytest.mark.parametrize(
    (
        "context_len",
        "expected_swa_tokens",
        "expected_kv_tokens",
        "gather_roundtrip_factor",
    ),
    [
        pytest.param(96, 96, 0, 0.0, id="below-window-96"),
        pytest.param(128, 128, 0, 0.0, id="at-window-128"),
        pytest.param(320, 128, 192, 0.0, id="outside-window-320"),
        pytest.param(
            2048,
            128,
            256,
            constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR,
            id="gather-capped-2048",
        ),
    ],
)
def test_csa_swa_window_priced_once_without_gather_double_count(
    context_len: int,
    expected_swa_tokens: int,
    expected_kv_tokens: int,
    gather_roundtrip_factor: float,
) -> None:
    """Verify CSA+SWA prices window once and excludes SWA reads from per_op gather."""
    (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        window_bytes_per_token,
        weight_bytes,
        whole_step_act_bytes,
        per_op_base_act_bytes,
    ) = _build_csa_swa_single_price_fixture()
    num_layers = csa_swa_profile.num_layers
    head_dim = csa_swa_profile.head_dim
    batch_size = base_decode_workload.batch
    workload = replace(base_decode_workload, context=context_len)
    scopes_csa_swa = scope_map(
        advisor.evaluate_scopes(csa_swa_profile, workload, hbm_chip)
    )
    swa_read_bytes = (
        num_layers * batch_size * expected_swa_tokens * window_bytes_per_token
    )
    selected_kv_read_bytes = (
        num_layers
        * batch_size
        * expected_kv_tokens
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    per_op_gather_act_bytes = gather_roundtrip_factor * selected_kv_read_bytes
    expected_whole_step_hbm_us = _expected_hbm_us(
        weight_bytes + swa_read_bytes + selected_kv_read_bytes + whole_step_act_bytes,
        hbm_chip,
    )
    expected_per_op_hbm_us = _expected_hbm_us(
        weight_bytes
        + swa_read_bytes
        + selected_kv_read_bytes
        + per_op_base_act_bytes
        + per_op_gather_act_bytes,
        hbm_chip,
    )
    expected_per_op_act_mb = round(
        (per_op_base_act_bytes + per_op_gather_act_bytes) / 1e6,
        3,
    )
    assert scopes_csa_swa["whole_step"].hbm_us == pytest.approx(
        expected_whole_step_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    _assert_rounded_per_op_hbm(
        scopes_csa_swa["per_op"], expected_per_op_act_mb, expected_per_op_hbm_us
    )


def test_csa_swa_zero_select_indexer_pricing() -> None:
    """Verify SWA-only and indexed zero-select CSA+SWA HBM and activation totals."""
    (
        hbm_chip,
        csa_swa_profile,
        base_decode_workload,
        _window_bytes_per_token,
        weight_bytes,
        _whole_step_act_bytes,
        per_op_base_act_bytes,
    ) = _build_csa_swa_single_price_fixture()
    _assert_swa_zero_select_indexer_pricing(
        csa_swa_profile,
        base_decode_workload,
        hbm_chip,
        weight_bytes,
        per_op_base_act_bytes,
    )


def test_sparse_zero_window_tokens_disables_separate_swa_gate() -> None:
    """Zero window_tokens ignores window_bytes_per_token so KV reads match FLOPs."""
    hbm_chip = make_chip("hbm")
    num_layers = 2
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    batch_size = 8
    context_tokens = 2048
    window_bytes_per_token = 512.0
    kv_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * head_dim,
            elem_bytes=float(constants.BF16_BYTES),
            users=(0, 1),
        ),
    )
    baseline_no_window = make_profile(
        "csa-no-swa-baseline",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            window_bytes_per_token=0.0,
            window_layers=(),
            select_tokens=0,
            index_heads=0,
            index_dim=0,
            kv_owners=kv_owners,
            index_owners=(),
            shared_kv_mqa=True,
        ),
    )
    degenerate_window_profiles = (
        models.finalize_model_profile(
            replace(
                baseline_no_window,
                name="csa-zero-window-with-layers",
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(0, 1),
                    select_tokens=0,
                    index_heads=0,
                    index_dim=0,
                    kv_owners=kv_owners,
                    index_owners=(),
                    shared_kv_mqa=True,
                ),
            )
        ),
        models.finalize_model_profile(
            replace(
                baseline_no_window,
                name="csa-zero-window-empty-layers",
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(),
                    select_tokens=0,
                    index_heads=0,
                    index_dim=0,
                    kv_owners=kv_owners,
                    index_owners=(),
                    shared_kv_mqa=True,
                ),
            )
        ),
    )
    workload = make_workload(
        "decode",
        batch=batch_size,
        tp=1,
        dp=1,
        context=context_tokens,
        dispatch_regime="zero_floor",
    )
    attn_params_per_layer = (
        2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    ) * hidden_size
    weight_bytes = num_layers * attn_params_per_layer * float(constants.BF16_BYTES)
    kv_read_bytes = (
        num_layers
        * batch_size
        * context_tokens
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    per_op_base_act_bytes = (
        4.0 * num_layers * batch_size * hidden_size * float(constants.BF16_BYTES)
    )
    whole_step_act_bytes = 2.0 * batch_size * hidden_size * float(constants.BF16_BYTES)
    expected_per_op_hbm_us = round(
        (
            (weight_bytes + kv_read_bytes + per_op_base_act_bytes)
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    expected_whole_step_hbm_us = round(
        (
            (weight_bytes + kv_read_bytes + whole_step_act_bytes)
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    baseline_report = advisor.advise(baseline_no_window, workload, hbm_chip)
    baseline_scopes = scope_map(baseline_report.scopes)

    for degenerate_profile in degenerate_window_profiles:
        degenerate_report = advisor.advise(degenerate_profile, workload, hbm_chip)
        degenerate_scopes = scope_map(degenerate_report.scopes)
        assert degenerate_scopes["per_op"].hbm_us == pytest.approx(
            expected_per_op_hbm_us, abs=us_rounding_bound
        )
        assert degenerate_scopes["whole_step"].hbm_us == pytest.approx(
            expected_whole_step_hbm_us, abs=us_rounding_bound
        )
        assert degenerate_report.hbm_used_gb == baseline_report.hbm_used_gb
        assert degenerate_scopes["per_op"].hbm_us == baseline_scopes["per_op"].hbm_us
        assert degenerate_scopes["per_op"].compute_us == (
            baseline_scopes["per_op"].compute_us
        )


def _assert_stray_index_owners_and_zero_head_msa(
    unindexed_csa_profile: models.ModelProfile,
    unindexed_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
    unindexed_baseline: tuple[float, float, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stray index owners and zero-head MSA match unindexed pricing."""
    expected_unindexed_act_mb, expected_unindexed_us, unindexed_weights = (
        unindexed_baseline
    )
    head_dim = unindexed_csa_profile.head_dim
    unindexed_base_sparse = unindexed_csa_profile.sparse_attn
    assert unindexed_base_sparse is not None
    stray_index_owner = make_cache_owner(
        layer=0,
        record_tokens=1.0,
        record_elems=128,
        elem_bytes=1.0,
        replication="per_rank",
        users=(0, 1),
    )
    stray_index_profiles = tuple(
        models.finalize_model_profile(
            replace(
                unindexed_csa_profile,
                name=f"csa-zero-index-{label}-with-stray-owners",
                sparse_attn=replace(
                    unindexed_base_sparse,
                    index_heads=idx_heads,
                    index_dim=idx_dim,
                    index_owners=(stray_index_owner,),
                ),
            )
        )
        for label, idx_heads, idx_dim in (("heads", 0, 128), ("dim", 4, 0))
    )
    decode_resident_workload = make_workload(
        "decode",
        batch=32,
        tp=1,
        dp=1,
        context=8192,
        dispatch_regime="zero_floor",
    )
    baseline_decode_report = advisor.advise(
        unindexed_csa_profile, decode_resident_workload, hbm_chip
    )
    baseline_decode_per_op = scope_map(baseline_decode_report.scopes)["per_op"]
    unit_tp_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    kv_wire_mb_decimals = 2
    expected_kv_wire_mb = round(
        (constants.DEFAULT_PREFILL_ISL * (2 * head_dim * float(constants.BF16_BYTES)))
        / 1e6,
        kv_wire_mb_decimals,
    )
    monkeypatch.setitem(
        regimes.DEPLOYMENT_PRESETS, unindexed_csa_profile.name, unit_tp_preset
    )
    baseline_handoff = advisor.advise_regimes(
        unindexed_csa_profile, hbm_chip
    ).disagg_handoff
    assert baseline_handoff is not None
    assert baseline_handoff.kv_wire_mb == pytest.approx(
        expected_kv_wire_mb, abs=10.0 ** (-kv_wire_mb_decimals)
    )

    for stray_profile in stray_index_profiles:
        _assert_rounded_per_op_hbm(
            scope_map(
                advisor.evaluate_scopes(stray_profile, unindexed_workload, hbm_chip)
            )["per_op"],
            expected_unindexed_act_mb,
            expected_unindexed_us,
        )
        stray_decode_report = advisor.advise(
            stray_profile, decode_resident_workload, hbm_chip
        )
        assert stray_decode_report.hbm_used_gb == baseline_decode_report.hbm_used_gb
        assert (
            scope_map(stray_decode_report.scopes)["per_op"].hbm_us
            == baseline_decode_per_op.hbm_us
        )
        monkeypatch.setitem(
            regimes.DEPLOYMENT_PRESETS, stray_profile.name, unit_tp_preset
        )
        stray_handoff = advisor.advise_regimes(stray_profile, hbm_chip).disagg_handoff
        assert stray_handoff is not None
        assert stray_handoff.kv_wire_mb == pytest.approx(
            expected_kv_wire_mb, abs=10.0 ** (-kv_wire_mb_decimals)
        )
        assert stray_handoff.kv_wire_mb == baseline_handoff.kv_wire_mb

    homogeneous_zero_idx_msa = models.finalize_model_profile(
        replace(
            unindexed_csa_profile,
            name="msa-homogeneous-zero-index-heads",
            layer_families=(),
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=128,
                index_heads=0,
                index_dim=128,
            ),
        )
    )
    assert homogeneous_zero_idx_msa.layer_families == ("msa",)
    _assert_rounded_per_op_hbm(
        scope_map(
            advisor.evaluate_scopes(
                homogeneous_zero_idx_msa, unindexed_workload, hbm_chip
            )
        )["per_op"],
        expected_unindexed_act_mb,
        expected_unindexed_us,
    )
    msa_decode_resident_gb = advisor.advise(
        homogeneous_zero_idx_msa, decode_resident_workload, hbm_chip
    ).hbm_used_gb
    expected_msa_resident_gb = round(
        (
            unindexed_weights
            + 2
            * decode_resident_workload.batch
            * decode_resident_workload.context
            * (2 * head_dim * float(constants.BF16_BYTES))
        )
        / BYTES_PER_GB,
        verdict.ROUND_GB_DECIMALS,
    )
    assert msa_decode_resident_gb == pytest.approx(
        expected_msa_resident_gb, abs=10.0 ** (-verdict.ROUND_GB_DECIMALS)
    )


def _build_ced_scan_cap_profile(
    base_profile: models.ModelProfile,
    max_scan_records: int,
) -> models.ModelProfile:
    """Build a 4-layer CED CSA profile with mixed capped and uncapped index owners."""
    return make_profile(
        "csa-ced-scan-cap-compressed",
        num_layers=4,
        hidden_size=base_profile.hidden_size,
        num_attention_heads=base_profile.num_attention_heads,
        num_kv_heads=base_profile.num_kv_heads,
        head_dim=base_profile.head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        ced_boundary=2,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=512.0,
            window_layers=(0, 1, 2, 3),
            select_tokens=128,
            index_heads=4,
            index_dim=128,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=2.0,
                    record_elems=256,
                    elem_bytes=float(constants.BF16_BYTES),
                    users=(0, 1, 2, 3),
                ),
            ),
            index_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=2.0,
                    record_elems=128,
                    elem_bytes=1.0,
                    users=(0, 1),
                    max_scan_records=None,
                ),
                make_cache_owner(
                    layer=2,
                    record_tokens=1.0,
                    record_elems=128,
                    elem_bytes=1.0,
                    users=(2, 3),
                    max_scan_records=max_scan_records,
                ),
            ),
            shared_kv_mqa=True,
        ),
    )


def _assert_ced_strict_reads_under_ced(
    ced_csa_profile: models.ModelProfile,
    unindexed_workload: specs.WorkloadSpec,
) -> None:
    """Verify strict sparse KV reads stay monotonic and constant across ISL."""
    window_tokens = 128
    select_tokens = 128
    kv_read_unit = (select_tokens / 2.0) * (256 * float(constants.BF16_BYTES))
    dec_blocks = math.ceil(window_tokens / constants.ATTN_TILE_TOKENS)
    byte_probe_chip = make_chip("hbm", hbm_bw_bytes_per_s=1_000_000.0)
    strict_reads: list[float] = []
    for seq_len in (1024, 1280, 2048, 4096, 8192, 16384, 32768, 65536):
        enc_blocks = math.ceil(seq_len / constants.ATTN_TILE_TOKENS)
        seq_gather_bytes = (2 * enc_blocks + 2 * dec_blocks) * kv_read_unit
        whole_scope = scope_map(
            advisor.evaluate_scopes(
                ced_csa_profile,
                replace(unindexed_workload, isl=seq_len, execution="ced"),
                byte_probe_chip,
            )
        )["whole_step"]
        strict_reads.append(
            whole_scope.step_floor_strict_us - whole_scope.hbm_us + seq_gather_bytes
        )
    assert all(
        prev_bytes <= next_bytes + 2.0 * ROUND_HALF_UNIT_US
        for prev_bytes, next_bytes in pairwise(strict_reads)
    )
    assert strict_reads[0] == pytest.approx(
        strict_reads[-1], abs=2.0 * ROUND_HALF_UNIT_US
    )


def _assert_ced_index_scan_cap_and_params(
    unindexed_csa_profile: models.ModelProfile,
    unindexed_workload: specs.WorkloadSpec,
    hbm_chip: specs.ChipSpec,
) -> None:
    """Verify CED scan-cap pricing and indexer parameter dropping without owners."""
    hidden_size = unindexed_csa_profile.hidden_size
    num_heads = unindexed_csa_profile.num_attention_heads
    num_kv_heads = unindexed_csa_profile.num_kv_heads
    head_dim = unindexed_csa_profile.head_dim
    prefill_isl = unindexed_workload.isl
    num_layers_ced, ced_boundary, window_tokens = 4, 2, 128
    select_tokens, index_heads, index_dim, max_scan_records = 128, 4, 128, 64
    ced_csa_profile = _build_ced_scan_cap_profile(
        unindexed_csa_profile, max_scan_records
    )
    full_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_csa_profile, replace(unindexed_workload, execution="full"), hbm_chip
        )
    )["per_op"]
    ced_per_op = scope_map(
        advisor.evaluate_scopes(
            ced_csa_profile, replace(unindexed_workload, execution="ced"), hbm_chip
        )
    )["per_op"]

    dec_scale = window_tokens / prefill_isl
    ced_scale = (
        ced_boundary * prefill_isl + (num_layers_ced - ced_boundary) * window_tokens
    ) / (num_layers_ced * prefill_isl)
    enc_scanned_records = 2 * (((prefill_isl + 1) / 2.0) / 2.0)
    dec_scanned_records = 2 * float(max_scan_records)
    g_full = math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
    g_dec = math.ceil(window_tokens / constants.ATTN_TILE_TOKENS)
    kv_read_unit = (select_tokens / 2.0) * (256 * float(constants.BF16_BYTES))
    base_act_full = (
        4.0 * num_layers_ced * prefill_isl * hidden_size * float(constants.BF16_BYTES)
    )
    weight_bytes = (
        num_layers_ced * (2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size
        + num_layers_ced * index_heads * index_dim * hidden_size
        + 2 * hidden_size * (index_dim + index_heads)
    ) * float(constants.BF16_BYTES)
    for observed_scope, active_scale, layer_dec_scale, dec_blocks in (
        (full_per_op, 1.0, 1.0, g_full),
        (ced_per_op, ced_scale, dec_scale, g_dec),
    ):
        total_scan_flops = enc_scanned_records + dec_scanned_records * layer_dec_scale
        # Unique HBM reads keep decoder layers at 1.0x when dec_scale > 0.
        unique_dec_scale = 1.0 if layer_dec_scale > 0.0 else 0.0
        total_scan_reads = enc_scanned_records + dec_scanned_records * unique_dec_scale
        kv_read_bytes = (2 * g_full + 2 * dec_blocks) * kv_read_unit
        kv_roundtrip_bytes = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_read_bytes
        indexer_score_act = (
            constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * prefill_isl
            * total_scan_flops
        )
        swa_read_bytes = (2 + 2 * unique_dec_scale) * window_tokens * 512.0
        index_read_bytes = total_scan_reads * index_dim * 1.0
        act_bytes = (
            base_act_full * active_scale + indexer_score_act + kv_roundtrip_bytes
        )
        total_io_bytes = (
            weight_bytes + swa_read_bytes + index_read_bytes + kv_read_bytes + act_bytes
        )
        _assert_scope_hbm_and_act(observed_scope, act_bytes, total_io_bytes, hbm_chip)

    _assert_ced_strict_reads_under_ced(ced_csa_profile, unindexed_workload)

    ced_base_sparse = ced_csa_profile.sparse_attn
    assert ced_base_sparse is not None
    # Non-tile-aligned CED window_tokens (192) proves ceil(192/128)=2 gather blocks.
    unaligned_ced_profile = models.finalize_model_profile(
        replace(
            ced_csa_profile,
            name="csa-ced-unaligned-window-gather",
            sparse_attn=replace(
                ced_base_sparse,
                window_tokens=192,
                index_owners=(
                    make_cache_owner(
                        layer=0,
                        record_tokens=2.0,
                        record_elems=128,
                        elem_bytes=1.0,
                        users=(0, 1),
                        max_scan_records=None,
                    ),
                ),
            ),
        )
    )
    unaligned_ced_per_op = scope_map(
        advisor.evaluate_scopes(
            unaligned_ced_profile,
            replace(unindexed_workload, execution="ced"),
            hbm_chip,
        )
    )["per_op"]
    assert unaligned_ced_per_op.act_hbm_mb < full_per_op.act_hbm_mb
    assert unaligned_ced_per_op.act_hbm_mb > ced_per_op.act_hbm_mb

    ced_without_index_owners = models.finalize_model_profile(
        replace(
            ced_csa_profile,
            name="csa-ced-without-index-owners",
            sparse_attn=replace(ced_base_sparse, index_owners=()),
        )
    )
    ced_zero_indexer = models.finalize_model_profile(
        replace(
            ced_csa_profile,
            name="csa-ced-zero-indexer",
            sparse_attn=replace(
                ced_base_sparse, index_heads=0, index_dim=0, index_owners=()
            ),
        )
    )
    expected_dropped_indexer_params = (
        num_layers_ced * index_heads * index_dim * hidden_size
        + len(ced_base_sparse.index_owners) * hidden_size * (index_dim + index_heads)
    )
    assert (
        roofline.compute_decoder_param_count(ced_csa_profile)
        - roofline.compute_decoder_param_count(ced_without_index_owners)
        == expected_dropped_indexer_params
    )
    assert roofline.compute_decoder_param_count(
        ced_without_index_owners
    ) == roofline.compute_decoder_param_count(ced_zero_indexer)


def test_sparse_indexer_roundtrip_respects_owners_scan_cap_and_ced_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per_op indexer roundtrip checks owners/heads, caps, and CED scale."""
    hbm_chip = make_chip("hbm")
    hidden_size = 512
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    prefill_isl = 1024
    gather_blocks = math.ceil(prefill_isl / constants.ATTN_TILE_TOKENS)
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    # ScopeEstimate.act_hbm_mb rounds activation traffic to 3 decimal places.
    act_hbm_mb_decimals = 3
    act_mb_rounding_bound = 10.0 ** (-act_hbm_mb_decimals)

    unindexed_csa_profile = make_profile(
        "csa-zero-index-heads-default-dim",
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            select_tokens=128,
            index_heads=0,
            index_dim=128,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=1.0,
                    record_elems=2 * head_dim,
                    elem_bytes=float(constants.BF16_BYTES),
                    users=(0, 1),
                ),
            ),
            index_owners=(),
        ),
    )
    unindexed_workload = make_workload(
        "prefill",
        batch=1,
        isl=prefill_isl,
        tp=1,
        dp=1,
        dispatch_regime="zero_floor",
    )
    unindexed_per_op = scope_map(
        advisor.evaluate_scopes(unindexed_csa_profile, unindexed_workload, hbm_chip)
    )["per_op"]
    unindexed_weights = (
        2
        * ((2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size)
        * float(constants.BF16_BYTES)
    )
    unindexed_kv_read = (
        2
        * gather_blocks
        * constants.ATTN_TILE_TOKENS
        * (2 * head_dim * float(constants.BF16_BYTES))
    )
    unindexed_base_act = (
        4.0 * 2 * prefill_isl * hidden_size * float(constants.BF16_BYTES)
    )
    unindexed_kv_rt = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * unindexed_kv_read
    expected_unindexed_act_mb = round(
        (unindexed_base_act + unindexed_kv_rt) / 1e6, act_hbm_mb_decimals
    )
    expected_unindexed_us = round(
        (
            (
                unindexed_weights
                + unindexed_kv_read
                + unindexed_base_act
                + unindexed_kv_rt
            )
            / hbm_chip.hbm_bw_bytes_per_s
        )
        * 1e6,
        verdict.ROUND_US_DECIMALS,
    )
    assert unindexed_per_op.act_hbm_mb == pytest.approx(
        expected_unindexed_act_mb, abs=act_mb_rounding_bound
    )
    assert unindexed_per_op.hbm_us == pytest.approx(
        expected_unindexed_us, abs=us_rounding_bound
    )

    _assert_stray_index_owners_and_zero_head_msa(
        unindexed_csa_profile,
        unindexed_workload,
        hbm_chip,
        (expected_unindexed_act_mb, expected_unindexed_us, unindexed_weights),
        monkeypatch,
    )
    _assert_ced_index_scan_cap_and_params(
        unindexed_csa_profile, unindexed_workload, hbm_chip
    )


def test_non_shared_swa_window_scales_by_local_kv_head_fraction() -> None:
    """Verify non-shared SWA window bytes scale by local over total KV heads."""
    tpu7x = make_chip()
    num_layers = 32
    batch_size = 32
    ctx_low = 64
    ctx_high = 256
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    tp_exceeds_heads_window_bytes = float(2 * 2 * 128 * constants.BF16_BYTES)
    tp_exceeds_heads_profile = make_profile(
        "swa-nonshared-tp8-nkv2",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=ctx_high,
            window_bytes_per_token=tp_exceeds_heads_window_bytes,
            window_layers=tuple(range(num_layers)),
            select_tokens=0,
            shared_kv_mqa=False,
        ),
    )
    tp8_workload_low = make_workload(
        "decode", batch=batch_size, tp=8, dcp=1, context=ctx_low
    )
    observed_delta_a_gb = measure_kv_context_delta_gb(
        tp_exceeds_heads_profile, tp8_workload_low, ctx_high, tpu7x
    )
    # 2 KV heads across TP8 yields ceil(2/8)=1 local KV head per rank (fraction 1/2).
    expected_delta_a_gb = (
        num_layers
        * batch_size
        * (ctx_high - ctx_low)
        * tp_exceeds_heads_window_bytes
        * (1.0 / 2.0)
    ) / BYTES_PER_GB
    assert observed_delta_a_gb == pytest.approx(
        expected_delta_a_gb, abs=gb_rounding_bound
    )

    kv_split_window_bytes = float(2 * 8 * 128 * constants.BF16_BYTES)
    kv_split_profile = make_profile(
        "swa-nonshared-kv-split4",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        dcp_span="kv_heads",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=ctx_high,
            window_bytes_per_token=kv_split_window_bytes,
            window_layers=tuple(range(num_layers)),
            select_tokens=0,
            shared_kv_mqa=False,
        ),
    )
    kv_split_no_swa_profile = models.finalize_model_profile(
        replace(
            kv_split_profile,
            name="msa-no-swa-baseline",
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                window_bytes_per_token=0.0,
                window_layers=(),
                select_tokens=0,
                shared_kv_mqa=False,
            ),
        )
    )
    kv_split_low = make_workload(
        "decode", batch=batch_size, tp=8, dcp=4, kv_split=4, context=ctx_low
    )
    observed_delta_b_gb = measure_kv_context_delta_gb(
        kv_split_profile, kv_split_low, ctx_high, tpu7x
    )
    baseline_delta_b_gb = measure_kv_context_delta_gb(
        kv_split_no_swa_profile, kv_split_low, ctx_high, tpu7x
    )
    # TP8 with kv_split=4 gives tp // kv_split = 2 groups, 4/8 local heads,
    # and kv_seq_split=4 sequence sharding so total window bytes are conserved.
    expected_kv_owner_delta_gb = (
        num_layers
        * batch_size
        * ((ctx_high - ctx_low) / 4.0)
        * (2 * 4 * 128 * float(constants.BF16_BYTES))
    ) / BYTES_PER_GB
    expected_swa_delta_b_gb = (
        num_layers
        * batch_size
        * ((ctx_high - ctx_low) / 4.0)
        * kv_split_window_bytes
        * (4.0 / 8.0)
    ) / BYTES_PER_GB
    assert (observed_delta_b_gb - baseline_delta_b_gb) == pytest.approx(
        expected_swa_delta_b_gb, abs=2.0 * gb_rounding_bound
    )
    assert observed_delta_b_gb == pytest.approx(
        expected_kv_owner_delta_gb + expected_swa_delta_b_gb, abs=gb_rounding_bound
    )


def test_sparse_owner_record_overhead_scales_consistently_with_replication() -> None:
    """Verify record_overhead_bytes scales across explicit and dtype paths."""
    tpu7x = make_chip()
    num_layers = 8
    num_kv_heads = 4
    head_dim = 128
    batch_size = 16
    ctx_low = 1024
    ctx_high = 17408
    delta_tokens = num_layers * batch_size * (ctx_high - ctx_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    def _build_overhead_profile(
        *,
        kv_dtype: str,
        replication: specs.SparseCacheReplication,
        kv_elem_bytes: float | None,
        idx_elem_bytes: float | None,
        overhead_bytes: float,
    ) -> models.ModelProfile:
        """Build a finalized MSA profile with configurable cache owner overhead."""
        return make_profile(
            f"overhead-{kv_dtype}-{replication}-{kv_elem_bytes}-{idx_elem_bytes}",
            num_layers=num_layers,
            hidden_size=1024,
            num_attention_heads=16,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            weight_dtype="bf16",
            kv_dtype=kv_dtype,
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=256,
                index_heads=4,
                index_dim=head_dim,
                kv_owners=tuple(
                    make_cache_owner(
                        layer=layer_idx,
                        record_tokens=1.0,
                        record_elems=2 * head_dim,
                        elem_bytes=kv_elem_bytes,
                        record_overhead_bytes=overhead_bytes,
                        replication=replication,
                        users=(layer_idx,),
                    )
                    for layer_idx in range(num_layers)
                ),
                index_owners=tuple(
                    make_cache_owner(
                        layer=layer_idx,
                        record_tokens=1.0,
                        record_elems=head_dim,
                        elem_bytes=idx_elem_bytes,
                        record_overhead_bytes=overhead_bytes,
                        replication=replication,
                        users=(layer_idx,),
                    )
                    for layer_idx in range(num_layers)
                ),
            ),
        )

    def _delta_gb(profile: models.ModelProfile, tp_degree: int) -> float:
        """Return the HBM GB delta between high and low context workloads."""
        return measure_kv_context_delta_gb(
            profile,
            make_workload("decode", batch=batch_size, tp=tp_degree, context=ctx_low),
            ctx_high,
            tpu7x,
        )

    kv_group_overhead_bytes = 4.0
    bf16_explicit = _build_overhead_profile(
        kv_dtype="bf16",
        replication="kv_head_group",
        kv_elem_bytes=float(constants.BF16_BYTES),
        idx_elem_bytes=float(constants.BF16_BYTES),
        overhead_bytes=kv_group_overhead_bytes,
    )
    bf16_derived = _build_overhead_profile(
        kv_dtype="bf16",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    expected_bf16_group_gb = (
        delta_tokens
        * (
            (2 * head_dim * float(constants.BF16_BYTES) + kv_group_overhead_bytes)
            * num_kv_heads
            + (head_dim * float(constants.BF16_BYTES) + kv_group_overhead_bytes)
            * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(bf16_explicit, 1) == pytest.approx(
        expected_bf16_group_gb, abs=gb_rounding_bound
    )
    assert _delta_gb(bf16_derived, 1) == pytest.approx(
        expected_bf16_group_gb, abs=gb_rounding_bound
    )

    tp_sharded_degree = 4
    tp_sharded_overhead = 16.0
    tp_explicit = _build_overhead_profile(
        kv_dtype="bf16",
        replication="tp_sharded",
        kv_elem_bytes=float(constants.BF16_BYTES),
        idx_elem_bytes=float(constants.BF16_BYTES),
        overhead_bytes=tp_sharded_overhead,
    )
    tp_derived = _build_overhead_profile(
        kv_dtype="bf16",
        replication="tp_sharded",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=tp_sharded_overhead,
    )
    expected_tp_sharded_gb = (
        delta_tokens
        * (
            (2 * head_dim * float(constants.BF16_BYTES) + tp_sharded_overhead)
            / tp_sharded_degree
            + (head_dim * float(constants.BF16_BYTES) + tp_sharded_overhead)
            / tp_sharded_degree
        )
    ) / BYTES_PER_GB
    assert _delta_gb(tp_explicit, tp_sharded_degree) == pytest.approx(
        expected_tp_sharded_gb, abs=gb_rounding_bound
    )
    assert _delta_gb(tp_derived, tp_sharded_degree) == pytest.approx(
        expected_tp_sharded_gb, abs=gb_rounding_bound
    )

    int4_derived = _build_overhead_profile(
        kv_dtype="int4_per_token_head",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    expected_int4_group_gb = (
        delta_tokens
        * (
            (2 * head_dim * 0.5 + kv_group_overhead_bytes) * num_kv_heads
            + constants.INT4_SCALE_PAGE_BYTES_PER_TOK
            + (
                head_dim * 0.5
                + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
                + kv_group_overhead_bytes
            )
            * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(int4_derived, 1) == pytest.approx(
        expected_int4_group_gb, abs=gb_rounding_bound
    )

    turboquant_derived = _build_overhead_profile(
        kv_dtype="turboquant_4bit_nc",
        replication="kv_head_group",
        kv_elem_bytes=None,
        idx_elem_bytes=None,
        overhead_bytes=kv_group_overhead_bytes,
    )
    # Packed TurboQuant 4-bit slot (head_dim=128, page_size=64) = 144.0 B/head.
    turboquant_kv_bytes_per_head = 144.0
    expected_turboquant_group_gb = (
        delta_tokens
        * (
            (turboquant_kv_bytes_per_head + kv_group_overhead_bytes) * num_kv_heads
            + (head_dim * 1.0 + kv_group_overhead_bytes) * num_kv_heads
        )
    ) / BYTES_PER_GB
    assert _delta_gb(turboquant_derived, 1) == pytest.approx(
        expected_turboquant_group_gb, abs=gb_rounding_bound
    )


def test_msa_mixed_phase_coalesces_speculative_verify_gather_blocks() -> None:
    """Verify MSA coalesces mixed verify rows while keeping non-spec mixed."""
    hbm_chip = make_chip("hbm")
    num_layers = 2
    hidden_size = 512
    num_heads = 8
    num_kv_heads = 2
    head_dim = 64
    index_heads = 4
    index_dim = 64
    select_tokens = 256
    msa_profile = make_profile(
        "msa-mixed-verify-coalesce",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=select_tokens,
            index_heads=index_heads,
            index_dim=index_dim,
        ),
    )
    batch_size = 4
    context_len = 4096
    chunk_size = 128
    spec_tokens = 7
    mixed_spec_workload = make_workload(
        "mixed",
        batch=batch_size,
        tp=1,
        dp=1,
        isl=context_len,
        chunk_size=chunk_size,
        spec_tokens=spec_tokens,
        context=context_len,
        dispatch_regime="zero_floor",
    )
    mixed_nospec_workload = replace(mixed_spec_workload, spec_tokens=0)

    attn_params = (2 * num_heads + 2 * num_kv_heads) * head_dim * hidden_size
    index_proj_params = (index_heads + 1) * index_dim * hidden_size
    weight_bytes = (
        num_layers
        * (attn_params + index_proj_params)
        * float(constants.DTYPE_BYTES["fp8"])
    )
    index_read_bytes = (
        num_layers
        * batch_size
        * context_len
        * (index_dim * float(constants.DTYPE_BYTES["fp8"]))
    )
    # Two rounded microsecond values enter: advisor hbm_us and rounded expected_us.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    kv_tensors_per_head = 2
    tile_tokens = float(constants.ATTN_TILE_TOKENS)
    mixed_two_block_spec_workload = replace(mixed_spec_workload, spec_tokens=8)

    for workload, verify_rows_per_req in (
        (mixed_spec_workload, spec_tokens + 1),
        (mixed_nospec_workload, 1),
        (mixed_two_block_spec_workload, 9),
    ):
        coalesced_blocks = batch_size * math.ceil(
            verify_rows_per_req / constants.MSA_VERIFY_BLOCK_TOKENS
        ) + math.ceil(chunk_size / constants.ATTN_TILE_TOKENS)
        kv_gather_bytes = (
            num_layers
            * coalesced_blocks
            * (select_tokens / tile_tokens)
            * (
                tile_tokens
                * kv_tensors_per_head
                * num_kv_heads
                * head_dim
                * float(constants.DTYPE_BYTES["fp8"])
            )
        )
        scopes = scope_map(advisor.evaluate_scopes(msa_profile, workload, hbm_chip))
        active_tokens = batch_size * verify_rows_per_req + chunk_size
        whole_step_act = 2.0 * active_tokens * hidden_size * float(constants.BF16_BYTES)
        per_op_base_act = (
            4.0 * num_layers * active_tokens * hidden_size * float(constants.BF16_BYTES)
        )
        per_op_idx_act = (
            constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * num_layers
            * active_tokens
            * context_len
        )
        per_op_kv_act = constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * kv_gather_bytes
        expected_whole_us = round(
            (
                (weight_bytes + index_read_bytes + kv_gather_bytes + whole_step_act)
                / hbm_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        expected_per_op_us = round(
            (
                (
                    weight_bytes
                    + index_read_bytes
                    + kv_gather_bytes
                    + per_op_base_act
                    + per_op_idx_act
                    + per_op_kv_act
                )
                / hbm_chip.hbm_bw_bytes_per_s
            )
            * 1e6,
            2,
        )
        assert scopes["whole_step"].hbm_us == pytest.approx(
            expected_whole_us, abs=us_rounding_bound
        )
        assert scopes["per_op"].hbm_us == pytest.approx(
            expected_per_op_us, abs=us_rounding_bound
        )


def test_sparse_attention_vmem_shards_index_heads_and_omits_window_gather() -> None:
    """Shard non-QSA index heads in VMEM and exclude window tokens from gather."""
    attention_heads = 16
    kv_heads = 8
    head_dimension = 128
    hidden_size = 512
    index_dimension = 64
    tensor_parallel = 8

    active_index_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=index_dimension,
            elem_bytes=1.0,
            users=(0, 1),
        ),
    )
    active_kv_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=2 * kv_heads * head_dimension,
            elem_bytes=1.0,
            users=(0, 1),
        ),
    )

    window_bytes_fp8 = float(
        2 * kv_heads * head_dimension * constants.DTYPE_BYTES["fp8"]
    )
    csa_window_only_profile = make_profile(
        "csa-window-only-vmem",
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=256,
            window_bytes_per_token=window_bytes_fp8,
            select_tokens=0,
            index_heads=32,
            index_dim=index_dimension,
            index_owners=active_index_owners,
        ),
    )
    window_only_workload = make_workload(
        "decode", batch=4, tp=tensor_parallel, kv_split=1
    )
    window_only_vmem = vmem.compute_per_token_vmem_bytes(
        csa_window_only_profile, window_only_workload
    )
    local_attention_heads = attention_heads // tensor_parallel
    local_kv_heads_split_one = kv_heads // tensor_parallel
    base_attention_bytes_split_one = (
        2 * (2 * local_attention_heads + 2 * local_kv_heads_split_one) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    sharded_index_heads = math.ceil(32 / tensor_parallel)
    expected_window_only_bytes = (
        base_attention_bytes_split_one
        + (sharded_index_heads + 1) * index_dimension * constants.BF16_BYTES
    )
    assert window_only_vmem["attn_scratch_bytes"] == expected_window_only_bytes

    csa_no_index_owners_profile = models.finalize_model_profile(
        replace(
            csa_window_only_profile,
            name="csa-window-no-index-owners",
            sparse_attn=make_sparse_spec(
                kind="csa",
                window_tokens=256,
                window_bytes_per_token=window_bytes_fp8,
                select_tokens=0,
                index_heads=32,
                index_dim=index_dimension,
                index_owners=(),
            ),
        )
    )
    assert (
        vmem.compute_per_token_vmem_bytes(
            csa_no_index_owners_profile, window_only_workload
        )["attn_scratch_bytes"]
        == base_attention_bytes_split_one
    )

    csa_select_profile = replace(
        csa_window_only_profile,
        name="csa-window-plus-select-vmem",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=256,
            window_bytes_per_token=window_bytes_fp8,
            select_tokens=512,
            index_heads=32,
            index_dim=index_dimension,
            kv_owners=active_kv_owners,
            index_owners=active_index_owners,
        ),
    )
    kv_split_degree = 4
    select_workload = make_workload(
        "decode", batch=4, tp=tensor_parallel, kv_split=kv_split_degree
    )
    select_vmem = vmem.compute_per_token_vmem_bytes(csa_select_profile, select_workload)
    local_kv_heads_split_four = math.ceil(
        kv_heads / (tensor_parallel // kv_split_degree)
    )
    base_attention_bytes_split_four = (
        2 * (2 * local_attention_heads + 2 * local_kv_heads_split_four) * head_dimension
        + 4 * local_attention_heads * head_dimension
    )
    expected_select_bytes = (
        base_attention_bytes_split_four
        + (sharded_index_heads + 1) * index_dimension * constants.BF16_BYTES
        + constants.WORD_ALIGN_BYTES * math.ceil(512 / kv_split_degree)
    )
    assert select_vmem["attn_scratch_bytes"] == expected_select_bytes

    csa_select_no_kv_owners_profile = models.finalize_model_profile(
        replace(
            csa_select_profile,
            name="csa-select-no-kv-owners",
            sparse_attn=make_sparse_spec(
                kind="csa",
                window_tokens=256,
                window_bytes_per_token=window_bytes_fp8,
                select_tokens=512,
                index_heads=32,
                index_dim=index_dimension,
                kv_owners=(),
                index_owners=active_index_owners,
            ),
        )
    )
    assert vmem.compute_per_token_vmem_bytes(
        csa_select_no_kv_owners_profile, select_workload
    )["attn_scratch_bytes"] == (
        base_attention_bytes_split_four
        + (sharded_index_heads + 1) * index_dimension * constants.BF16_BYTES
    )

    qsa_profile = make_profile(
        "qsa-replicated-index-vmem",
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="qsa",
            window_tokens=0,
            select_tokens=512,
            index_heads=16,
            index_dim=index_dimension,
        ),
    )
    qsa_vmem = vmem.compute_per_token_vmem_bytes(qsa_profile, window_only_workload)
    expected_qsa_bytes = (
        base_attention_bytes_split_one
        + 16 * index_dimension * constants.BF16_BYTES
        + 1 * index_dimension * constants.FP32_BYTES
        + constants.WORD_ALIGN_BYTES * 512
    )
    assert qsa_vmem["attn_scratch_bytes"] == expected_qsa_bytes


def test_sparse_pcp_ring_comm_uses_active_kv_owners_and_shared_mqa() -> None:
    """Price sparse PCP ring attention over active KV owners rather than GQA heads."""
    chip_spec = make_chip()
    num_layers = 4
    hidden_size = 512
    attention_heads = 8
    kv_heads = 2
    head_dimension = 128
    chunk_tokens = 1024
    pcp_degree = 4
    record_tokens = 2.0
    record_elements = 128
    owner_count = 2

    csa_pcp_profile = make_profile(
        "csa-shared-mqa-pcp-ring",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            select_tokens=256,
            index_heads=8,
            index_dim=64,
            shared_kv_mqa=True,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=record_tokens,
                    record_elems=record_elements,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(0, 1),
                ),
                make_cache_owner(
                    layer=2,
                    record_tokens=record_tokens,
                    record_elems=record_elements,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(2, 3),
                ),
            ),
        ),
    )
    pcp_prefill_workload = make_workload(
        "prefill",
        batch=1,
        isl=chunk_tokens,
        chunk_size=chunk_tokens,
        tp=1,
        pcp=pcp_degree,
        ep=1,
        dcp=1,
        dispatch_regime="zero_floor",
    )
    pcp_scopes = scope_map(
        advisor.evaluate_scopes(csa_pcp_profile, pcp_prefill_workload, chip_spec)
    )
    local_chunk_tokens = chunk_tokens // pcp_degree
    active_owner_bytes_per_token = owner_count * (record_elements * 1.0 / record_tokens)
    # Two rounded microsecond terms enter: advisor comm_us and rounded expected_comm_us.
    comm_us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    pcp_ring_hops_s = num_layers * (pcp_degree - 1) * chip_spec.collective_latency_s
    expected_comm_us = round(
        (
            (pcp_degree - 1)
            * local_chunk_tokens
            * active_owner_bytes_per_token
            / chip_spec.ici_link_bw_bytes_per_s
            + pcp_ring_hops_s
        )
        * 1e6,
        2,
    )
    assert pcp_scopes["per_op"].comm_us == pytest.approx(
        expected_comm_us, abs=comm_us_rounding_bound
    )

    _assert_tp_pp_mixed_kv_owners_pcp_ring(
        chip_spec,
        pcp_prefill_workload,
        (num_layers, hidden_size, attention_heads, head_dimension),
        chunk_tokens,
        comm_us_rounding_bound,
    )


def _assert_tp_pp_mixed_kv_owners_pcp_ring(
    chip_spec: specs.ChipSpec,
    pcp_prefill_workload: advisor.WorkloadSpec,
    model_dims: tuple[int, int, int, int],
    chunk_tokens: int,
    comm_us_rounding_bound: float,
) -> None:
    """Verify mixed per-rank and KV-group PCP ring comm across TP and PP stages."""
    num_layers, hidden_size, attention_heads, head_dimension = model_dims
    pcp_degree = pcp_prefill_workload.pcp
    local_chunk_tokens = chunk_tokens // pcp_degree
    tp_pp_kv_heads = 8
    tensor_parallel = 4
    pipeline_stages = 2
    per_rank_elems = 128
    per_rank_record_tokens = 2.0
    group_elems = 256
    group_record_tokens = 4.0
    mixed_owners_profile = make_profile(
        "csa-tp-pp-mixed-replication-ring",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=tp_pp_kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            select_tokens=256,
            index_heads=8,
            index_dim=64,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=per_rank_record_tokens,
                    record_elems=per_rank_elems,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="per_rank",
                    users=(0, 1),
                ),
                make_cache_owner(
                    layer=2,
                    record_tokens=group_record_tokens,
                    record_elems=group_elems,
                    elem_bytes=1.0,
                    record_overhead_bytes=0.0,
                    replication="kv_head_group",
                    users=(2, 3),
                ),
            ),
        ),
    )
    mixed_owners_no_kv_profile = models.finalize_model_profile(
        replace(
            mixed_owners_profile,
            name="csa-tp-pp-no-kv-owners",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", mixed_owners_profile.sparse_attn),
                kv_owners=(
                    make_cache_owner(
                        layer=0,
                        record_tokens=1.0,
                        record_elems=0,
                        elem_bytes=1.0,
                        record_overhead_bytes=0.0,
                        replication="per_rank",
                        users=(),
                    ),
                ),
            ),
        )
    )
    tp_pp_pcp_workload = replace(
        pcp_prefill_workload, tp=tensor_parallel, pp=pipeline_stages
    )
    tp_pp_scopes = scope_map(
        advisor.evaluate_scopes(mixed_owners_profile, tp_pp_pcp_workload, chip_spec)
    )
    tp_pp_empty_scopes = scope_map(
        advisor.evaluate_scopes(
            mixed_owners_no_kv_profile, tp_pp_pcp_workload, chip_spec
        )
    )
    stage_plan = roofline.build_stage_plan(
        mixed_owners_profile, tp_pp_pcp_workload, chip_spec
    )
    local_layers = stage_plan.slowest_stage.num_layers
    local_kv_group_heads = math.ceil(tp_pp_kv_heads / tensor_parallel)
    stage0_owner_bytes_per_tok = per_rank_elems * 1.0 / per_rank_record_tokens
    stage1_owner_bytes_per_tok = (
        local_kv_group_heads * group_elems * 1.0 / group_record_tokens
    )
    ici_only_chip = replace(
        chip_spec,
        hbm_bw_bytes_per_s=1e18,
        bf16_flops_per_s=1e18,
        fp8_flops_per_s=1e18,
        int8_flops_per_s=1e18,
        vector_f32_ops_per_s=1e18,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    mixed_e2e_per_op = roofline.evaluate_pipeline_stage_totals(
        mixed_owners_profile,
        tp_pp_pcp_workload,
        ici_only_chip,
        advisor.evaluate_scopes(
            mixed_owners_profile, tp_pp_pcp_workload, ici_only_chip
        ),
    )["per_op"]
    empty_e2e_per_op = roofline.evaluate_pipeline_stage_totals(
        mixed_owners_no_kv_profile,
        tp_pp_pcp_workload,
        ici_only_chip,
        advisor.evaluate_scopes(
            mixed_owners_no_kv_profile, tp_pp_pcp_workload, ici_only_chip
        ),
    )["per_op"]
    expected_stage0_ring_s = (
        (pcp_degree - 1)
        * local_chunk_tokens
        * stage0_owner_bytes_per_tok
        / chip_spec.ici_link_bw_bytes_per_s
    )
    expected_stage1_ring_s = (
        (pcp_degree - 1)
        * local_chunk_tokens
        * stage1_owner_bytes_per_tok
        / chip_spec.ici_link_bw_bytes_per_s
    )
    assert (
        mixed_e2e_per_op.e2e_bound_us - empty_e2e_per_op.e2e_bound_us
    ) == pytest.approx(
        (expected_stage0_ring_s + expected_stage1_ring_s) * 1e6,
        abs=2.0 * comm_us_rounding_bound,
    )
    mixed_owner_bytes_per_token = (
        stage0_owner_bytes_per_tok
        if stage_plan.slowest_stage.stage_index == 0
        else stage1_owner_bytes_per_tok
    )
    expected_ring_comm_s = (
        (pcp_degree - 1)
        * local_chunk_tokens
        * mixed_owner_bytes_per_token
        / chip_spec.ici_link_bw_bytes_per_s
    )
    token_residual_bytes = (
        local_chunk_tokens * hidden_size * float(constants.BF16_BYTES)
    )
    num_all_reduces = mixed_owners_profile.ar_slots_per_layer * local_layers
    ar_transfer_s = (
        2.0
        * (tensor_parallel - 1)
        / tensor_parallel
        * token_residual_bytes
        / chip_spec.ici_link_bw_bytes_per_s
    )
    ar_latency_s = round(math.log2(tensor_parallel)) * chip_spec.collective_latency_s
    xla_hbm_coll_s = (
        2.0 * num_all_reduces * token_residual_bytes / chip_spec.hbm_bw_bytes_per_s
    )
    pp_stage_s = (
        token_residual_bytes / chip_spec.ici_link_bw_bytes_per_s
        + chip_spec.collective_latency_s
    )
    tp_pp_pcp_hops_s = local_layers * (pcp_degree - 1) * chip_spec.collective_latency_s
    expected_tp_pp_comm_us = round(
        (
            num_all_reduces * (ar_transfer_s + ar_latency_s)
            + xla_hbm_coll_s
            + pp_stage_s
            + expected_ring_comm_s
            + tp_pp_pcp_hops_s
        )
        * 1e6,
        2,
    )
    assert tp_pp_scopes["per_op"].comm_us == pytest.approx(
        expected_tp_pp_comm_us, abs=comm_us_rounding_bound
    )
    assert (
        tp_pp_scopes["per_op"].comm_us - tp_pp_empty_scopes["per_op"].comm_us
    ) == pytest.approx(expected_ring_comm_s * 1e6, abs=comm_us_rounding_bound)


def _assert_sparse_wide_dcp_kv_split(
    wide_dcp_profile: models.ModelProfile,
    chip_spec: specs.ChipSpec,
    tensor_parallel: int,
    kv_split_degree: int,
    expected_local_kv_heads: int,
) -> None:
    """Verify sparse wide-DCP pricing honors explicit kv_split beyond DCP=1."""
    head_dim = wide_dcp_profile.head_dim
    hidden_size = wide_dcp_profile.hidden_size
    local_sparse_layers, index_heads, index_kv_heads, index_dim = 4, 8, 1, 64
    select_tokens, sparse_batch, sparse_context = 256, 4, 8192
    tile_tokens = constants.ATTN_TILE_TOKENS
    fp8_bytes = float(constants.DTYPE_BYTES["fp8"])

    sparse_wide_profile = models.finalize_model_profile(
        replace(
            wide_dcp_profile,
            name="wide-dcp-sparse-explicit-kv-split",
            num_layers=local_sparse_layers,
            num_attention_layers=local_sparse_layers,
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_dim=index_dim,
            ),
        )
    )
    sparse_kv_split_workload = make_workload(
        "decode",
        batch=sparse_batch,
        isl=sparse_context,
        context=sparse_context,
        tp=tensor_parallel,
        dcp=1,
        kv_split=kv_split_degree,
        dispatch_regime="zero_floor",
    )
    sparse_kv_split_scopes = scope_map(
        advisor.evaluate_scopes(
            sparse_wide_profile, sparse_kv_split_workload, chip_spec
        )
    )
    local_attn_heads = wide_dcp_profile.num_attention_heads // tensor_parallel
    local_kv_weight_heads = math.ceil(wide_dcp_profile.num_kv_heads / tensor_parallel)
    local_attn_params = (
        2 * (local_attn_heads + local_kv_weight_heads) * head_dim * hidden_size
    )
    local_idx_params = (
        (math.ceil(index_heads / tensor_parallel) + index_kv_heads)
        * index_dim
        * hidden_size
    )
    sparse_weight_bytes = (
        local_sparse_layers * (local_attn_params + local_idx_params) * fp8_bytes
    )
    sparse_index_read_bytes = (
        local_sparse_layers
        * sparse_batch
        * (sparse_context / kv_split_degree)
        * index_dim
        * fp8_bytes
    )
    sparse_kv_gather_bytes = (
        local_sparse_layers
        * sparse_batch
        * (select_tokens / (tile_tokens * kv_split_degree))
        * (tile_tokens * 2 * expected_local_kv_heads * head_dim * fp8_bytes)
    )
    # Each layer reads/writes 4x residual activations per token in per_op scope.
    sparse_per_op_activations = (
        4.0 * local_sparse_layers * sparse_batch * hidden_size * constants.BF16_BYTES
        + constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
        * local_sparse_layers
        * sparse_batch
        * (sparse_context / kv_split_degree)
        + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR * sparse_kv_gather_bytes
    )
    expected_sparse_hbm_us = _expected_hbm_us(
        sparse_weight_bytes
        + sparse_index_read_bytes
        + sparse_kv_gather_bytes
        + sparse_per_op_activations,
        chip_spec,
    )
    assert sparse_kv_split_scopes["per_op"].hbm_us == pytest.approx(
        expected_sparse_hbm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def test_sparse_tp_group_wide_dcp_honors_explicit_kv_split() -> None:
    """Honor explicit kv_split > dcp on sparse wide-DCP pricing."""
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
        intermediate_size=0,
        weight_dtype="fp8",
        kv_dtype="fp8",
        dcp_span="tp_group",
    )
    expected_local_kv_heads = min(
        kv_heads, math.ceil(kv_heads * kv_split_degree / tensor_parallel)
    )
    _assert_sparse_wide_dcp_kv_split(
        wide_dcp_profile,
        chip_spec,
        tensor_parallel,
        kv_split_degree,
        expected_local_kv_heads,
    )


@pytest.mark.parametrize(
    ("num_kv_heads_total", "tp_degree", "expected_local_heads"),
    [
        pytest.param(4, 1, 4, id="kvh4-tp1"),
        pytest.param(5, 1, 5, id="kvh5-tp1"),
        pytest.param(8, 1, 8, id="kvh8-tp1"),
        pytest.param(16, 2, 8, id="kvh16-tp2"),
    ],
)
def test_int4_kv_scale_page_tiles_scale_past_four_local_kv_heads(
    num_kv_heads_total: int,
    tp_degree: int,
    expected_local_heads: int,
) -> None:
    """Verify 4-bit KV scale pages charge ceil(local_kv_heads / 4) tiles per token."""
    tpu7x_chip = make_chip()
    num_layers = 8
    head_dim = 128
    batch_size = 16
    context_low = 1024
    context_high = 9216
    delta_tokens = num_layers * batch_size * (context_high - context_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    # One 8x128 FP32 scale tile holds K and V scales for 4 local KV heads.
    int4_scale_page_head_capacity = 4
    tile_tokens = constants.ATTN_TILE_TOKENS

    num_attention_heads = max(num_kv_heads_total, tp_degree * 2)
    expected_scale_tiles = math.ceil(
        expected_local_heads / int4_scale_page_head_capacity
    )
    expected_bytes_per_token = (
        2.0
        * expected_local_heads
        * head_dim
        * constants.DTYPE_BYTES["int4_per_token_head"]
        + expected_scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    )
    expected_delta_gb = (delta_tokens * expected_bytes_per_token) / BYTES_PER_GB

    dense_profile = make_profile(
        f"int4-dense-kv{num_kv_heads_total}-tp{tp_degree}",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads_total,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="int4_per_token_head",
    )
    homogeneous_msa_profile = models.finalize_model_profile(
        replace(
            dense_profile,
            name=f"int4-msa-kv{num_kv_heads_total}-tp{tp_degree}",
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
            ),
        )
    )
    explicit_kv_owners = tuple(
        make_cache_owner(
            layer=layer_index,
            record_tokens=float(tile_tokens),
            record_elems=tile_tokens * 2 * head_dim,
            elem_bytes=None,
            record_overhead_bytes=0.0,
            replication="kv_head_group",
            users=(layer_index,),
        )
        for layer_index in range(num_layers)
    )
    explicit_msa_profile = models.finalize_model_profile(
        replace(
            dense_profile,
            name=f"int4-explicit-msa-kv{num_kv_heads_total}-tp{tp_degree}",
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=2048,
                index_heads=0,
                index_dim=0,
                kv_owners=explicit_kv_owners,
                index_owners=(),
            ),
        )
    )

    workload_low = make_workload(
        "decode",
        batch=batch_size,
        tp=tp_degree,
        dcp=1,
        context=context_low,
    )
    for profile in (dense_profile, homogeneous_msa_profile, explicit_msa_profile):
        observed_delta_gb = measure_kv_context_delta_gb(
            profile, workload_low, context_high, tpu7x_chip
        )
        assert observed_delta_gb == pytest.approx(
            expected_delta_gb, abs=gb_rounding_bound
        )


@pytest.mark.parametrize(
    ("sparse_kind", "replication", "owner_dims"),
    [
        pytest.param(
            "csa",
            "per_rank",
            (4, 2, 1, float(constants.WORD_ALIGN_BYTES), 4),
            id="csa-per_rank-kvh4",
        ),
        pytest.param(
            "csa",
            "per_rank",
            (8, 2, 1, float(constants.WORD_ALIGN_BYTES), 8),
            id="csa-per_rank-kvh8",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (4, 2, 2, 0.0, 2),
            id="msa-tp_sharded-kvh4",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (8, 2, 2, 0.0, 4),
            id="msa-tp_sharded-kvh8",
        ),
        pytest.param(
            "msa",
            "tp_sharded",
            (16, 2, 2, 0.0, 8),
            id="msa-tp_sharded-kvh16",
        ),
    ],
)
def test_int4_kv_owner_replication_scale_tiles(
    sparse_kind: constants.SparseAttnKind,
    replication: constants.SparseCacheReplication,
    owner_dims: tuple[int, int, int, float, int],
) -> None:
    """Verify 4-bit KV scale tiles match stored heads for per_rank and tp_sharded."""
    tpu7x_chip = make_chip()
    num_layers, head_dim, batch_size, context_low, context_high = (
        8,
        128,
        16,
        1024,
        9216,
    )
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    int4_elem_bytes = constants.DTYPE_BYTES["int4_per_token_head"]
    (
        num_kv_heads,
        tp_degree,
        dcp_degree,
        overhead_bytes,
        expected_stored_heads,
    ) = owner_dims
    tp_divisor = float(tp_degree) if replication == "tp_sharded" else 1.0
    record_elems = 2 * num_kv_heads * head_dim
    expected_scale_tiles = max(
        1, math.ceil(expected_stored_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
    )
    expected_record_bytes = (
        record_elems * int4_elem_bytes + overhead_bytes
    ) / tp_divisor + expected_scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
    stored_tokens_per_rank = (
        num_layers * batch_size * (context_high - context_low)
    ) / float(dcp_degree)
    owner_profile = make_profile(
        f"int4-{replication}-kv{num_kv_heads}-tp{tp_degree}-dcp{dcp_degree}",
        num_layers=num_layers,
        hidden_size=1024,
        num_attention_heads=max(num_kv_heads, tp_degree * 2),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="int4_per_token_head",
        sparse_attn=make_sparse_spec(
            kind=sparse_kind,
            window_tokens=0,
            select_tokens=2048,
            index_heads=0,
            index_dim=0,
            kv_owners=tuple(
                make_cache_owner(
                    layer=layer_index,
                    record_tokens=1.0,
                    record_elems=record_elems,
                    elem_bytes=None,
                    record_overhead_bytes=overhead_bytes,
                    replication=replication,
                    users=(layer_index,),
                )
                for layer_index in range(num_layers)
            ),
            index_owners=(),
        ),
    )
    observed_delta_gb = measure_kv_context_delta_gb(
        owner_profile,
        make_workload(
            "decode",
            batch=batch_size,
            tp=tp_degree,
            dcp=dcp_degree,
            context=context_low,
        ),
        context_high,
        tpu7x_chip,
    )
    assert observed_delta_gb == pytest.approx(
        (stored_tokens_per_rank * expected_record_bytes) / BYTES_PER_GB,
        abs=gb_rounding_bound,
    )


def test_sparse_zero_window_tokens_keeps_dense_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep dense KV wire bytes in disagg handoff when window_tokens is zero."""
    tpu7x_chip = make_chip()
    num_layers = 4
    hidden_size = 512
    attention_heads = 4
    kv_heads = 4
    head_dimension = 128
    window_bytes_per_token = 512.0
    baseline_profile = make_profile(
        "csa-zero-window-disagg-baseline",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="qsa",
            window_tokens=0,
            window_bytes_per_token=0.0,
            window_layers=(),
            kv_owners=(),
            shared_kv_mqa=False,
        ),
    )
    degenerate_profiles = (
        models.finalize_model_profile(
            replace(
                baseline_profile,
                name="csa-zero-window-with-layers-disagg",
                sparse_attn=make_sparse_spec(
                    kind="qsa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=tuple(range(num_layers)),
                    kv_owners=(),
                    shared_kv_mqa=False,
                ),
            )
        ),
        models.finalize_model_profile(
            replace(
                baseline_profile,
                name="csa-zero-window-empty-layers-disagg",
                sparse_attn=make_sparse_spec(
                    kind="qsa",
                    window_tokens=0,
                    window_bytes_per_token=window_bytes_per_token,
                    window_layers=(),
                    kv_owners=(),
                    shared_kv_mqa=False,
                ),
            )
        ),
    )
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, baseline_profile.name, unit_preset)
    baseline_handoff = advisor.advise_regimes(
        baseline_profile, tpu7x_chip
    ).disagg_handoff
    assert baseline_handoff is not None

    dense_kv_bytes_per_token_per_layer = (
        2 * kv_heads * head_dimension * float(constants.BF16_BYTES)
    )
    expected_dense_kv_wire_bytes = (
        num_layers * constants.DEFAULT_PREFILL_ISL * dense_kv_bytes_per_token_per_layer
    )
    # DisaggHandoffSpec.kv_wire_mb rounds to 2 decimals; two rounded values enter.
    kv_wire_mb_decimals = 2
    kv_wire_mb_rounding_bound = 2.0 * (0.5 * 10.0 ** (-kv_wire_mb_decimals))
    expected_dense_kv_wire_mb = round(
        expected_dense_kv_wire_bytes / 1e6, kv_wire_mb_decimals
    )

    for degenerate_profile in degenerate_profiles:
        monkeypatch.setitem(
            regimes.DEPLOYMENT_PRESETS, degenerate_profile.name, unit_preset
        )
        handoff = advisor.advise_regimes(degenerate_profile, tpu7x_chip).disagg_handoff
        assert handoff is not None
        assert handoff.kv_wire_mb > 0.0
        assert handoff.kv_wire_mb == pytest.approx(
            expected_dense_kv_wire_mb, abs=kv_wire_mb_rounding_bound
        )
        assert handoff.kv_wire_mb == baseline_handoff.kv_wire_mb


def _assert_disagg_kv_wire_mb(
    monkeypatch: pytest.MonkeyPatch,
    profile: models.ModelProfile,
    expected_kv_bytes: float,
) -> specs.DisaggHandoffSpec:
    """Register unit deployment preset and verify public handoff KV wire MB."""
    tpu7x_chip = make_chip()
    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    bytes_per_mb = 1_000_000.0
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile.name, unit_preset)
    handoff = advisor.advise_regimes(profile, tpu7x_chip).disagg_handoff
    assert handoff is not None
    assert handoff.kv_wire_mb == pytest.approx(
        expected_kv_bytes / bytes_per_mb, abs=ROUND_HALF_UNIT_HANDOFF_MB
    )
    return handoff


def test_sparse_attn_disagg_handoff_wire_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P/D handoff KV wire bytes for CSA, QSA, and FP8/INT4 MSA profiles."""
    isl = constants.DEFAULT_PREFILL_ISL
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    expected_csa_kv_wire = (
        sum(
            (isl / owner.record_tokens)
            * (
                owner.record_elems * (owner.elem_bytes or 0.0)
                + owner.record_overhead_bytes
            )
            for owner in (*csa_spec.kv_owners, *csa_spec.index_owners)
        )
        + len(csa_spec.window_layers)
        * min(isl, csa_spec.window_tokens)
        * csa_spec.window_bytes_per_token
        + float(csa_spec.kv_owner_ring_bytes_per_req)
    )
    csa_handoff = _assert_disagg_kv_wire_mb(
        monkeypatch, csa_profile, expected_csa_kv_wire
    )
    assert csa_handoff.state_wire_mb == 0.0

    _, (qsa_profile, _), (msa_profile, _) = build_saturation_test_profiles()
    qsa_sparse = qsa_profile.sparse_attn
    assert qsa_sparse is not None
    expected_qsa_kv_wire = qsa_profile.num_attention_layers * (
        isl
        * 2.0
        * qsa_profile.num_kv_heads
        * qsa_profile.head_dim
        * constants.DTYPE_BYTES["fp8"]
        + (isl / float(qsa_sparse.index_compress_ratio))
        * qsa_sparse.index_dim
        * float(constants.FP32_BYTES)
    )
    _assert_disagg_kv_wire_mb(monkeypatch, qsa_profile, expected_qsa_kv_wire)

    msa_sparse = msa_profile.sparse_attn
    assert msa_sparse is not None
    expected_msa_fp8_kv_wire = (
        msa_profile.num_attention_layers
        * isl
        * (
            2.0
            * msa_profile.num_kv_heads
            * msa_profile.head_dim
            * constants.DTYPE_BYTES["fp8"]
            + msa_sparse.index_dim * constants.DTYPE_BYTES["fp8"]
        )
    )
    _assert_disagg_kv_wire_mb(monkeypatch, msa_profile, expected_msa_fp8_kv_wire)

    msa_window_bytes_per_token = float(
        2
        * msa_profile.num_kv_heads
        * msa_profile.head_dim
        * constants.DTYPE_BYTES["fp8"]
    )
    msa_int4_profile = models.finalize_model_profile(
        replace(
            msa_profile,
            name="synthetic-msa-int4-swa",
            kv_dtype="int4_per_token_head",
            sparse_attn=replace(
                msa_sparse,
                window_bytes_per_token=msa_window_bytes_per_token,
                window_layers=tuple(range(msa_profile.num_attention_layers)),
            ),
        )
    )
    tile_tokens = constants.ATTN_TILE_TOKENS
    scale_tiles = math.ceil(
        msa_int4_profile.num_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS
    )
    int4_kv_page_bytes = (
        tile_tokens
        * 2
        * msa_int4_profile.head_dim
        * constants.DTYPE_BYTES["int4_per_token_head"]
        * msa_int4_profile.num_kv_heads
        + scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK * tile_tokens
    )
    int4_index_record_bytes = (
        msa_sparse.index_dim * constants.DTYPE_BYTES["int4_per_token_head"]
        + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
    )
    expected_msa_int4_kv_wire = msa_int4_profile.num_attention_layers * (
        (isl / float(tile_tokens)) * int4_kv_page_bytes
        + isl * int4_index_record_bytes
        + min(isl, msa_sparse.window_tokens) * msa_window_bytes_per_token
    )
    _assert_disagg_kv_wire_mb(monkeypatch, msa_int4_profile, expected_msa_int4_kv_wire)


def _build_window_pcp_test_profile(
    name: str,
    *,
    geometry: tuple[int, int, int],
    window_tokens: int,
    window_bytes_per_token: float,
    kv_owners: tuple[specs.SparseCacheOwner, ...] = (),
) -> models.ModelProfile:
    """Build a finalized sparse profile for sliding-window PCP ring tests."""
    num_layers, kv_heads, head_dimension = geometry
    return make_profile(
        name,
        num_layers=num_layers,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=kv_heads,
        head_dim=head_dimension,
        intermediate_size=0,
        weight_dtype="bf16",
        kv_dtype="bf16",
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=window_tokens,
            window_bytes_per_token=window_bytes_per_token,
            window_layers=tuple(range(num_layers)),
            kv_owners=kv_owners,
            shared_kv_mqa=False,
        ),
    )


@dataclass(frozen=True)
class WindowPcpRingScenario:
    """Parameterized sliding-window PCP ring transfer verification scenario."""

    name: str
    geometry: tuple[int, int, int]
    window_tokens: int
    isl: int
    phase: specs.Phase = "prefill"
    batch: int = 1
    chunk_size: int = 0
    microbatches: int = 0
    tp: int = 1
    pp: int = 1
    pcp: int = 4
    kv_owners: tuple[specs.SparseCacheOwner, ...] = ()
    check_mode: str = ""


WINDOW_PCP_KV_OWNERS = (
    make_cache_owner(
        layer=0,
        record_tokens=2.0,
        record_elems=128,
        elem_bytes=1.0,
        record_overhead_bytes=0.0,
        replication="per_rank",
        users=(0, 1),
    ),
    make_cache_owner(
        layer=2,
        record_tokens=2.0,
        record_elems=128,
        elem_bytes=1.0,
        record_overhead_bytes=0.0,
        replication="per_rank",
        users=(2, 3),
    ),
)

WINDOW_PCP_RING_CASES = [
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-pcp-activation",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            chunk_size=1024,
            check_mode="pcp1_zero",
        ),
        id="activates_above_one",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-pcp-cap",
            geometry=(4, 4, 128),
            window_tokens=2048,
            isl=1024,
            chunk_size=1024,
            check_mode="dense_cap",
        ),
        id="caps_at_dense_form",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-only-two-requests",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            batch=2,
            microbatches=1,
            check_mode="double_batch",
        ),
        id="doubles_for_two_prefill_requests",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-plus-owners-pcp",
            geometry=(4, 4, 128),
            window_tokens=256,
            isl=1024,
            chunk_size=1024,
            kv_owners=WINDOW_PCP_KV_OWNERS,
            check_mode="sum_owners",
        ),
        id="sums_both_terms",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-mixed-phase-pcp",
            geometry=(4, 4, 128),
            window_tokens=128,
            isl=1024,
            phase="mixed",
            batch=8,
            chunk_size=1024,
            check_mode="mixed_batch_invariant",
        ),
        id="uses_chunk_requests",
    ),
    pytest.param(
        WindowPcpRingScenario(
            name="csa-window-tp-pp-pcp",
            geometry=(6, 4, 128),
            window_tokens=256,
            isl=2048,
            tp=2,
            pp=2,
            check_mode="tp_pp_and_decode_verify",
        ),
        id="scales_with_tp_pp_and_zeros_in_decode_verify",
    ),
]


def _expected_window_pcp_comm_us(
    scenario: WindowPcpRingScenario,
    window_bytes_per_token: float,
    chip_spec: specs.ChipSpec,
) -> float:
    """Compute expected PCP sliding-window plus KV-owner ring latency in us."""
    num_layers, kv_heads, _head_dim = scenario.geometry
    if scenario.phase == "mixed":
        tokens_per_rank = scenario.chunk_size // scenario.pcp
        prefill_requests = max(1.0, (tokens_per_rank * scenario.pcp) / scenario.isl)
    else:
        tokens_per_rank = (scenario.batch * scenario.isl) // scenario.pcp
        prefill_requests = float(scenario.batch)
    window_ring_tokens = min(
        prefill_requests * scenario.window_tokens,
        (scenario.pcp - 1) * tokens_per_rank,
    )
    pp_layers = math.ceil(num_layers / scenario.pp)
    head_scale = (kv_heads // scenario.tp) / kv_heads
    window_ring_bytes = (
        window_ring_tokens * pp_layers * window_bytes_per_token * head_scale
    )
    owner_ring_bytes = sum(
        (scenario.pcp - 1)
        * tokens_per_rank
        * (owner.record_elems * (owner.elem_bytes or 0.0) / owner.record_tokens)
        for owner in scenario.kv_owners
    )
    total_us = (
        (window_ring_bytes + owner_ring_bytes) / chip_spec.ici_link_bw_bytes_per_s
    ) * 1e6
    if scenario.check_mode != "tp_pp_and_decode_verify" and scenario.pcp > 1:
        total_us += (
            pp_layers * (scenario.pcp - 1) * chip_spec.collective_latency_s * 1e6
        )
    return (
        total_us
        if scenario.check_mode == "tp_pp_and_decode_verify"
        else round(total_us, verdict.ROUND_US_DECIMALS)
    )


def _window_pcp_per_op_comm_us(
    profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    chip_spec: specs.ChipSpec,
) -> float:
    """Evaluate `per_op.comm_us` for one window-PCP scenario profile and workload."""
    return scope_map(advisor.evaluate_scopes(profile, workload, chip_spec))[
        "per_op"
    ].comm_us


def _assert_window_pcp_tp_pp_and_decode_verify(
    window_profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    scenario: WindowPcpRingScenario,
    expected_comm_us: float,
) -> None:
    """Assert TP/PP window ring scaling and zero window ring in decode/verify."""
    chip_spec = make_chip()
    zero_kv_owners = (
        make_cache_owner(
            layer=0,
            record_tokens=1.0,
            record_elems=0,
            elem_bytes=1.0,
            record_overhead_bytes=0.0,
            replication="per_rank",
            users=(),
        ),
    )
    baseline_profile = _build_window_pcp_test_profile(
        f"{scenario.name}-baseline",
        geometry=scenario.geometry,
        window_tokens=0,
        window_bytes_per_token=0.0,
        kv_owners=zero_kv_owners,
    )
    unsharded_workload = replace(workload, tp=1, pp=1)
    sharded_delta_us = _window_pcp_per_op_comm_us(
        window_profile, workload, chip_spec
    ) - _window_pcp_per_op_comm_us(baseline_profile, workload, chip_spec)
    unsharded_delta_us = _window_pcp_per_op_comm_us(
        window_profile, unsharded_workload, chip_spec
    ) - _window_pcp_per_op_comm_us(baseline_profile, unsharded_workload, chip_spec)
    # Two rounded microsecond terms enter each delta subtraction.
    us_rounding_bound = 2.0 * ROUND_HALF_UNIT_US
    assert sharded_delta_us == pytest.approx(expected_comm_us, abs=us_rounding_bound)
    # Scaling by (tp * pp) multiplies the unrounded term alongside both deltas.
    scaling_us_bound = float(scenario.tp * scenario.pp + 1) * us_rounding_bound
    assert unsharded_delta_us == pytest.approx(
        scenario.tp * scenario.pp * sharded_delta_us, abs=scaling_us_bound
    )
    for non_prefill_phase, verify_spec_tokens in (("decode", 0), ("verify", 3)):
        phase_workload = make_workload(
            non_prefill_phase,
            batch=4,
            tp=scenario.tp,
            pp=scenario.pp,
            pcp=scenario.pcp,
            ep=1,
            dcp=1,
            context=scenario.isl,
            spec_tokens=verify_spec_tokens,
            dispatch_regime="zero_floor",
        )
        for check_workload in (phase_workload, replace(phase_workload, tp=1, pp=1)):
            assert _window_pcp_per_op_comm_us(
                window_profile, check_workload, chip_spec
            ) == _window_pcp_per_op_comm_us(baseline_profile, check_workload, chip_spec)


def _assert_window_pcp_extra_check(
    window_profile: models.ModelProfile,
    workload: specs.WorkloadSpec,
    scenario: WindowPcpRingScenario,
    primary_comm_us: float,
) -> None:
    """Assert mode-specific sliding-window PCP ring invariants."""
    chip_spec = make_chip()
    window_bytes_per_token = (
        window_profile.sparse_attn.window_bytes_per_token
        if window_profile.sparse_attn is not None
        else 0.0
    )
    if scenario.check_mode == "pcp1_zero":
        assert (
            _window_pcp_per_op_comm_us(
                window_profile, replace(workload, pcp=1), chip_spec
            )
            == 0.0
        )
    elif scenario.check_mode == "dense_cap":
        assert scenario.window_tokens > (scenario.pcp - 1) * (
            scenario.isl // scenario.pcp
        )
        dense_profile = models.finalize_model_profile(
            replace(window_profile, name="dense-pcp-ring-reference", sparse_attn=None)
        )
        assert primary_comm_us == _window_pcp_per_op_comm_us(
            dense_profile, workload, chip_spec
        )
    elif scenario.check_mode == "double_batch":
        pp_layers = math.ceil(scenario.geometry[0] / scenario.pp)
        pcp_hop_us = (
            pp_layers * (scenario.pcp - 1) * chip_spec.collective_latency_s * 1e6
        )
        single_comm_us = _window_pcp_per_op_comm_us(
            window_profile, replace(workload, batch=1), chip_spec
        )
        assert (primary_comm_us - pcp_hop_us) == pytest.approx(
            2.0 * (single_comm_us - pcp_hop_us), abs=3.0 * ROUND_HALF_UNIT_US
        )
    elif scenario.check_mode == "sum_owners":
        pp_layers = math.ceil(scenario.geometry[0] / scenario.pp)
        pcp_hop_us = (
            pp_layers * (scenario.pcp - 1) * chip_spec.collective_latency_s * 1e6
        )
        window_only_profile = _build_window_pcp_test_profile(
            "csa-window-component-only",
            geometry=scenario.geometry,
            window_tokens=scenario.window_tokens,
            window_bytes_per_token=window_bytes_per_token,
            kv_owners=(),
        )
        owners_only_profile = _build_window_pcp_test_profile(
            "csa-owners-component-only",
            geometry=scenario.geometry,
            window_tokens=0,
            window_bytes_per_token=0.0,
            kv_owners=scenario.kv_owners,
        )
        summed_components_us = (
            _window_pcp_per_op_comm_us(window_only_profile, workload, chip_spec)
            + _window_pcp_per_op_comm_us(owners_only_profile, workload, chip_spec)
            - pcp_hop_us
        )
        assert primary_comm_us == pytest.approx(
            summed_components_us, abs=3.0 * ROUND_HALF_UNIT_US
        )
    elif scenario.check_mode == "mixed_batch_invariant":
        assert primary_comm_us == _window_pcp_per_op_comm_us(
            window_profile, replace(workload, batch=1), chip_spec
        )
    else:
        msg = f"Unknown check_mode: {scenario.check_mode!r}"
        raise ValueError(msg)


@pytest.mark.parametrize("scenario", WINDOW_PCP_RING_CASES)
def test_sparse_window_pcp_ring_comm(scenario: WindowPcpRingScenario) -> None:
    """Verify sliding-window PCP ring bytes, caps, sums, and TP/PP/phase gating."""
    chip_spec = make_chip()
    _num_layers, kv_heads, head_dimension = scenario.geometry
    kv_tensors_per_head = 2
    window_bytes_per_token = float(
        kv_tensors_per_head * kv_heads * head_dimension * float(constants.BF16_BYTES)
    )
    window_profile = _build_window_pcp_test_profile(
        scenario.name,
        geometry=scenario.geometry,
        window_tokens=scenario.window_tokens,
        window_bytes_per_token=window_bytes_per_token,
        kv_owners=scenario.kv_owners,
    )
    workload = make_workload(
        scenario.phase,
        batch=scenario.batch,
        isl=scenario.isl,
        chunk_size=scenario.chunk_size,
        microbatches=scenario.microbatches,
        tp=scenario.tp,
        pp=scenario.pp,
        pcp=scenario.pcp,
        ep=1,
        dcp=1,
        dispatch_regime="zero_floor",
    )
    expected_comm_us = _expected_window_pcp_comm_us(
        scenario, window_bytes_per_token, chip_spec
    )
    if scenario.check_mode == "tp_pp_and_decode_verify":
        _assert_window_pcp_tp_pp_and_decode_verify(
            window_profile, workload, scenario, expected_comm_us
        )
        return
    primary_comm_us = _window_pcp_per_op_comm_us(window_profile, workload, chip_spec)
    assert primary_comm_us == pytest.approx(
        expected_comm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    _assert_window_pcp_extra_check(window_profile, workload, scenario, primary_comm_us)


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": ["bad"]},
            id="kv_source-str_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [True]},
            id="kv_source-bool_elem",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": "0,1"},
            id="kv_source-str",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": 3},
            id="kv_source-int",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": ["bad"]},
            id="index_source-str_elem",
        ),
        pytest.param(
            "compress_ratios",
            {"kv_source_layer_ids": [0], "compress_ratios": ["bad"]},
            id="compress_ratios-str_elem",
        ),
    ],
)
def test_malformed_hf_sparse_layer_and_ratio_sequences_fail(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify malformed sparse integer sequences fail instead of zeroing."""
    config_mapping = make_hf_config("dense", text_overrides=extra_fields)
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-sparse-seq")


@pytest.mark.parametrize(
    ("extra_fields", "expected_kind"),
    [
        pytest.param(
            {"linear_attn_config": {"kda_layers": None, "full_attn_layers": None}},
            "zero_linear",
            id="absent-none",
        ),
        pytest.param(
            {"linear_attn_config": {"kda_layers": [], "full_attn_layers": []}},
            "zero_linear",
            id="absent-empty",
        ),
        pytest.param(
            {"kv_source_layer_ids": [0, 4]},
            "sparse",
            id="valid-csa-layers",
        ),
    ],
)
def test_hf_layer_and_ratio_sequences_accept_absent_and_valid_lists(
    extra_fields: dict[str, object],
    expected_kind: str,
) -> None:
    """Verify absent linear layer lists parse 0 layers and valid CSA lists parse."""
    config_mapping = make_hf_config("dense", text_overrides=extra_fields)
    profile = models.parse_hf_config_profile(config_mapping, name="valid-seq")
    if expected_kind == "sparse":
        assert profile.sparse_attn is not None
        assert tuple(owner.layer for owner in profile.sparse_attn.kv_owners) == (0, 4)
    else:
        assert profile.num_linear_layers == 0


def test_msa_zero_blocks_preserved() -> None:
    """Verify explicit zero MSA fields stay 0 instead of falling back to defaults."""
    zero_msa_config = make_hf_config(
        "dense",
        text_overrides={
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_block_size": 128,
                "sparse_local_block": 0,
                "sparse_topk_blocks": 0,
                "sparse_num_index_heads": 0,
                "sparse_index_dim": 0,
            }
        },
    )
    zero_profile = models.parse_hf_config_profile(zero_msa_config, name="msa-zero")
    assert zero_profile.sparse_attn is not None
    assert zero_profile.sparse_attn.window_tokens == 0
    assert zero_profile.sparse_attn.select_tokens == 0
    assert zero_profile.sparse_attn.index_heads == 0
    assert zero_profile.sparse_attn.index_dim == 0


@pytest.mark.parametrize(
    ("field_name", "sparse_config"),
    [
        pytest.param("sparse_attention_config", "bad", id="non_mapping"),
        pytest.param(
            "use_sparse_attention",
            {"use_sparse_attention": "false"},
            id="use_sparse-str",
        ),
        pytest.param(
            "use_sparse_attention",
            {"use_sparse_attention": 1},
            id="use_sparse-int",
        ),
        *[
            pytest.param(
                key,
                {"use_sparse_attention": True, key: bad_value},
                id=f"{key}-{type(bad_value).__name__}_{bad_value}",
            )
            for key in (
                "sparse_local_block",
                "sparse_topk_blocks",
                "sparse_block_size",
                "sparse_num_index_heads",
                "sparse_index_dim",
            )
            for bad_value in (-1, True, False)
        ],
    ],
)
def test_msa_zero_blocks_preserved_and_invalid_fields_rejected(
    field_name: str,
    sparse_config: object,
) -> None:
    """Verify invalid MSA sparse_attention_config shapes and scalar values fail."""
    bad_config = make_hf_config(
        "dense", text_overrides={"sparse_attention_config": sparse_config}
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(bad_config, name="bad-msa")


CSA_LAYER_TEST_LAYERS = 8


@pytest.mark.parametrize(
    ("field_name", "extra_fields"),
    [
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [-1]},
            id="kv_source-negative",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [CSA_LAYER_TEST_LAYERS]},
            id="kv_source-oob",
        ),
        pytest.param(
            "kv_source_layer_ids",
            {"kv_source_layer_ids": [2, 2]},
            id="kv_source-duplicate",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [-1]},
            id="index_source-negative",
        ),
        pytest.param(
            "index_source_layer_ids",
            {
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [CSA_LAYER_TEST_LAYERS],
            },
            id="index_source-oob",
        ),
        pytest.param(
            "index_source_layer_ids",
            {"kv_source_layer_ids": [0], "index_source_layer_ids": [3, 3]},
            id="index_source-duplicate",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [-2, *([1] * (CSA_LAYER_TEST_LAYERS - 1))],
            },
            id="compress_ratios-negative",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [*([1] * CSA_LAYER_TEST_LAYERS), -1],
            },
            id="compress_ratios-trailing_neg",
        ),
        pytest.param(
            "compress_ratios",
            {
                "kv_source_layer_ids": [0],
                "compress_ratios": [2] * (CSA_LAYER_TEST_LAYERS - 1),
            },
            id="compress_ratios-short",
        ),
    ],
)
def test_csa_layers_reject_out_of_bounds_duplicates_and_mismatch(
    field_name: str,
    extra_fields: dict[str, object],
) -> None:
    """Verify CSA layer IDs and ratios reject out-of-bounds, duplicates, and short."""
    config_mapping = make_hf_config(
        "dense", num_layers=CSA_LAYER_TEST_LAYERS, text_overrides=extra_fields
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-csa-layers")


def test_csa_compress_ratios_accepts_trailing_zeros() -> None:
    """Accept CSA compress_ratios lists padded with trailing zeros beyond num_layers."""
    trailing_config = make_hf_config(
        "dense",
        num_layers=CSA_LAYER_TEST_LAYERS,
        text_overrides={
            "kv_source_layer_ids": [0],
            "compress_ratios": [*([2] * CSA_LAYER_TEST_LAYERS), 0, 0],
        },
    )
    trailing_profile = models.parse_hf_config_profile(
        trailing_config, name="csa-trailing"
    )
    assert trailing_profile.sparse_attn is not None
    expected_record_tokens = 2.0
    assert len(trailing_profile.sparse_attn.kv_owners) == 1
    assert trailing_profile.sparse_attn.kv_owners[0].record_tokens == (
        expected_record_tokens
    )
    assert trailing_profile.sparse_attn.kv_owners[0].users == tuple(
        range(CSA_LAYER_TEST_LAYERS)
    )


@pytest.mark.parametrize(
    ("expected_field", "override_entry"),
    [
        pytest.param("sparse_attn", {"sparse_attn": "csa"}, id="sparse_attn-str"),
        pytest.param("kind", {"sparse_attn": {}}, id="sparse_attn-missing_kind"),
        pytest.param(
            "kv_owners",
            {"sparse_attn": {"kind": "csa", "kv_owners": "bad"}},
            id="kv_owners-str",
        ),
        pytest.param(
            "kv_owners",
            {"sparse_attn": {"kind": "csa", "kv_owners": ["bad"]}},
            id="kv_owners-elem_str",
        ),
        pytest.param(
            "layer",
            {"sparse_attn": {"kind": "csa", "kv_owners": [{}]}},
            id="kv_owners-missing_layer",
        ),
        pytest.param(
            "index_owners",
            {"sparse_attn": {"kind": "csa", "index_owners": 123}},
            id="index_owners-int",
        ),
        pytest.param(
            "index_owners",
            {"sparse_attn": {"kind": "csa", "index_owners": ["bad"]}},
            id="index_owners-elem_str",
        ),
    ],
)
def test_preset_parsers_reject_wrong_sparse_containers_and_missing_keys(
    expected_field: str,
    override_entry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify sparse preset sub-parsers fail with MegakernelConfigError."""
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


def test_cli_auto_parallelism_forwards_execution_for_prefill_ced_pcp_legality(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify CLI auto-TP forwards --execution to recommend_parallelism."""
    ced_model_name = "synthetic-ced-auto-tp"
    ced_raw_config = make_hf_config(
        "csa", num_layers=8, ced_boundary=4, sliding_window=128
    )
    register_synthetic_config(monkeypatch, tmp_path, ced_model_name, ced_raw_config)
    monkeypatch.setitem(models.REGISTERED_MODEL_ALIASES, ced_model_name, ced_model_name)
    advise_calls: list[specs.WorkloadSpec] = []
    original_advise = cli.advise

    def _recording_advise(
        profile_arg: models.ModelProfile | str,
        workload_arg: specs.WorkloadSpec,
        chip_arg: advisor.ChipSpec | str = constants.DEFAULT_CHIP,
        plan_error: str = "",
        measurements: object = None,
    ) -> advisor.AdvisorReport:
        """Record calls to `cli.advise` before delegating."""
        advise_calls.append(workload_arg)
        return original_advise(
            profile_arg,
            workload_arg,
            chip_arg,
            plan_error=plan_error,
            measurements=cast("specs.MeasurementsData | None", measurements),
        )

    monkeypatch.setattr(cli, "advise", _recording_advise)
    with pytest.raises(
        errors.MegakernelConfigError, match="execution='ced' does not support pcp > 1"
    ):
        cli.main(
            [
                "--model",
                ced_model_name,
                "--phase",
                "prefill",
                "--pcp",
                "2",
                "--execution",
                "ced",
                "--json",
            ]
        )
    assert not advise_calls


def _build_sparse_scalar_int_hf_config(
    field_name: str, field_value: object
) -> dict[str, object]:
    """Build an HF config mapping exercising one sparse scalar integer field."""
    context_by_field: dict[str, dict[str, object]] = {
        "indexer_budget": {},
        "indexer_compress_ratio": {"indexer_budget": 128},
        "indexer_n_heads": {"indexer_budget": 128},
        "indexer_kv_heads": {"indexer_budget": 128},
        "indexer_head_dim": {"indexer_budget": 128},
        "index_head_dim": {"kv_source_layer_ids": [0]},
        "sliding_window": {"kv_source_layer_ids": [0]},
        "candidate_source_layer_id": {"kv_source_layer_ids": [0]},
        "candidate_topk_blocks": {"kv_source_layer_ids": [0]},
        "candidate_block_size": {"kv_source_layer_ids": [0]},
        "index_topk": {"kv_source_layer_ids": [0]},
        "index_n_heads": {"kv_source_layer_ids": [0]},
    }
    return make_hf_config(
        "moe", text_overrides={**context_by_field[field_name], field_name: field_value}
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        *[
            pytest.param(field_name, bad_value, id=f"{field_name}-{bad_id}")
            for field_name in (
                "indexer_budget",
                "indexer_compress_ratio",
                "indexer_n_heads",
                "indexer_kv_heads",
                "indexer_head_dim",
                "index_head_dim",
                "sliding_window",
                "candidate_source_layer_id",
                "candidate_topk_blocks",
                "candidate_block_size",
                "index_topk",
                "index_n_heads",
            )
            for bad_id, bad_value in (("true", True), ("float", 1.5), ("neg1", -1))
        ],
        pytest.param("indexer_compress_ratio", 0, id="indexer_compress_ratio-zero"),
        pytest.param("indexer_n_heads", 0, id="indexer_n_heads-zero"),
        pytest.param("indexer_kv_heads", 0, id="indexer_kv_heads-zero"),
        pytest.param("indexer_head_dim", 0, id="indexer_head_dim-zero"),
        pytest.param("index_head_dim", 0, id="index_head_dim-zero"),
    ],
)
def test_new_hf_sparse_scalar_int_fields_reject_invalid_values(
    field_name: str, invalid_value: object
) -> None:
    """Verify sparse HF scalar int fields reject bools, floats, and out-of-range."""
    config_mapping = _build_sparse_scalar_int_hf_config(field_name, invalid_value)
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(config_mapping, name="bad-sparse-scalar-int")


@pytest.mark.parametrize("field_name", ["indexer_budget", "sliding_window"])
def test_hf_sparse_scalar_int_zero_allowed_fields_preserve_zero(
    field_name: str,
) -> None:
    """Verify explicit zero is accepted for zero-allowed sparse scalar int fields."""
    profile = models.parse_hf_config_profile(
        _build_sparse_scalar_int_hf_config(field_name, 0),
        name=f"zero-{field_name}",
    )
    if field_name == "indexer_budget":
        assert profile.sparse_attn is None
    else:
        assert profile.sparse_attn is not None
        assert profile.sparse_attn.window_tokens == 0
        assert profile.sparse_attn.window_layers == ()


@pytest.mark.parametrize(
    (
        "extra_fields",
        "expected_select_tokens",
        "expected_index_heads",
        "expected_scan_records",
    ),
    [
        pytest.param(
            {"index_topk": 0, "index_n_heads": 0},
            0,
            0,
            32,
            id="index_zero",
        ),
        pytest.param(
            {"index_topk": 64, "index_n_heads": 8},
            64,
            8,
            32,
            id="index_distinct_topk_and_heads",
        ),
        pytest.param(
            {"candidate_topk_blocks": 0},
            None,
            None,
            None,
            id="candidate_topk_zero",
        ),
        pytest.param(
            {"candidate_block_size": 0},
            None,
            None,
            None,
            id="candidate_block_size_zero",
        ),
    ],
)
def test_hf_csa_zero_index_and_candidate_bounds(
    extra_fields: dict[str, int],
    expected_select_tokens: int | None,
    expected_index_heads: int | None,
    expected_scan_records: int | None,
) -> None:
    """Verify zero CSA index and candidate fields preserve zero or disable scan cap."""
    config = make_hf_config(
        "moe",
        text_overrides={
            "kv_source_layer_ids": [0, 2],
            "index_source_layer_ids": [0, 2],
            "candidate_source_layer_id": 0,
            "candidate_topk_blocks": 4,
            "candidate_block_size": 8,
            **extra_fields,
        },
    )
    profile = models.parse_hf_config_profile(config, name="csa-zero-bounds")
    assert profile.sparse_attn is not None
    if expected_select_tokens is not None:
        assert profile.sparse_attn.select_tokens == expected_select_tokens
    if expected_index_heads is not None:
        assert profile.sparse_attn.index_heads == expected_index_heads
    assert profile.sparse_attn.index_owners[0].max_scan_records is None
    assert profile.sparse_attn.index_owners[1].max_scan_records == expected_scan_records


@pytest.mark.parametrize(
    ("expected_field", "apply_profile_override", "preset_overrides"),
    [
        pytest.param(
            "window_layers",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(kind="msa", window_layers=(4,)),
            ),
            {"sparse_attn": {"kind": "msa", "window_layers": [4]}},
            id="window_layers-oob",
        ),
        pytest.param(
            "window_layers",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(kind="msa", window_layers=(1, 1)),
            ),
            {"sparse_attn": {"kind": "msa", "window_layers": [1, 1]}},
            id="window_layers-duplicate",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    kv_owners=(make_cache_owner(layer=4, users=(0,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 4, "users": [0]}],
                }
            },
            id="kv_owners-layer_oob",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    kv_owners=(
                        make_cache_owner(layer=0, users=(0,)),
                        make_cache_owner(layer=0, users=(1,)),
                    ),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [
                        {"layer": 0, "users": [0]},
                        {"layer": 0, "users": [1]},
                    ],
                }
            },
            id="kv_owners-layer_duplicate",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    kv_owners=(make_cache_owner(layer=0, users=(4,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 0, "users": [4]}],
                }
            },
            id="kv_owners-user_oob",
        ),
        pytest.param(
            "kv_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    kv_owners=(make_cache_owner(layer=0, users=(1, 1)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "kv_owners": [{"layer": 0, "users": [1, 1]}],
                }
            },
            id="kv_owners-user_duplicate",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    index_owners=(make_cache_owner(layer=4, users=(0,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 4, "users": [0]}],
                }
            },
            id="index_owners-layer_oob",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    index_owners=(
                        make_cache_owner(layer=0, users=(0,)),
                        make_cache_owner(layer=0, users=(1,)),
                    ),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [
                        {"layer": 0, "users": [0]},
                        {"layer": 0, "users": [1]},
                    ],
                }
            },
            id="index_owners-layer_duplicate",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    index_owners=(make_cache_owner(layer=0, users=(4,)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 0, "users": [4]}],
                }
            },
            id="index_owners-user_oob",
        ),
        pytest.param(
            "index_owners",
            lambda profile: replace(
                profile,
                sparse_attn=make_sparse_spec(
                    kind="csa",
                    index_owners=(make_cache_owner(layer=0, users=(2, 2)),),
                ),
            ),
            {
                "sparse_attn": {
                    "kind": "csa",
                    "index_owners": [{"layer": 0, "users": [2, 2]}],
                }
            },
            id="index_owners-user_duplicate",
        ),
    ],
)
def test_finalize_and_preset_reject_invalid_sparse_layer_refs(
    expected_field: str,
    apply_profile_override: Callable[[models.ModelProfile], models.ModelProfile],
    preset_overrides: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify finalize_model_profile and presets reject invalid sparse layer IDs."""
    base_profile = models.parse_hf_config_profile(
        make_hf_config("dense", num_layers=4), name="direct-layer-check"
    )
    bad_direct_profile = apply_profile_override(base_profile)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.finalize_model_profile(bad_direct_profile)

    write_single_preset_json(tmp_path, preset_overrides)
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(errors.MegakernelConfigError, match=re.escape(expected_field)):
        models.load_model_presets()


def test_hf_o_lora_rank_and_o_groups_accept_valid_bounds() -> None:
    """Accept o_lora_rank=0 and o_groups=2 in HF config parsing."""
    valid_zero_config = make_hf_config(
        "dense", text_overrides={"o_lora_rank": 0, "o_groups": 2}
    )
    valid_profile = models.parse_hf_config_profile(
        valid_zero_config, name="valid-o-lora-zero"
    )
    assert valid_profile.o_lora_rank == 0
    expected_o_groups = 2
    assert valid_profile.o_groups == expected_o_groups


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        pytest.param("o_lora_rank", True, id="o_lora_rank-true"),
        pytest.param("o_lora_rank", False, id="o_lora_rank-false"),
        pytest.param("o_lora_rank", 1.5, id="o_lora_rank-float"),
        pytest.param("o_lora_rank", -1, id="o_lora_rank-neg"),
        pytest.param("o_groups", 0, id="o_groups-zero"),
        pytest.param("o_groups", True, id="o_groups-true"),
        pytest.param("o_groups", False, id="o_groups-false"),
        pytest.param("o_groups", 1.5, id="o_groups-float"),
        pytest.param("o_groups", -1, id="o_groups-neg"),
    ],
)
def test_hf_o_lora_rank_and_o_groups_validate_scalar_bounds(
    field_name: str,
    bad_value: object,
) -> None:
    """Reject bool, float, and out-of-range HF o_lora_rank and o_groups values."""
    bad_config = make_hf_config("dense", text_overrides={field_name: bad_value})
    with pytest.raises(
        models.UnsupportedArchitectureError, match=re.escape(field_name)
    ):
        models.parse_hf_config_profile(bad_config, name="bad-o-lora-groups")


def test_msa_homogeneous_owners_scale_with_index_kv_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MSA index owners scale HBM and wire bytes with index_kv_heads."""
    chip_spec = make_chip()
    num_layers = 16
    num_kv_heads = 4
    head_dim = 128
    index_dim = 256
    batch_size = 64
    tp_degree = 4
    ctx_low = 1024
    ctx_high = 65536
    delta_tokens = num_layers * batch_size * (ctx_high - ctx_low)
    gb_rounding_bound = 10.0 ** (-verdict.ROUND_GB_DECIMALS)

    def _make_homogeneous_msa(index_kv_heads: int) -> models.ModelProfile:
        """Build finalized homogeneous MSA profile with `index_kv_heads`."""
        return make_profile(
            f"msa-homo-idx-kvh-{index_kv_heads}",
            num_layers=num_layers,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=0,
            kv_dtype="fp8",
            sparse_attn=make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=1024,
                index_heads=8,
                index_kv_heads=index_kv_heads,
                index_dim=index_dim,
            ),
        )

    profile_kvh1 = _make_homogeneous_msa(1)
    profile_kvh2 = _make_homogeneous_msa(2)
    assert profile_kvh1.sparse_attn is not None
    assert profile_kvh2.sparse_attn is not None
    _, idx_owners_kvh1 = vmem.synthesize_homogeneous_owners(
        profile_kvh1.sparse_attn, profile_kvh1, num_layers
    )
    _, idx_owners_kvh2 = vmem.synthesize_homogeneous_owners(
        profile_kvh2.sparse_attn, profile_kvh2, num_layers
    )
    assert idx_owners_kvh1[0].record_elems == index_dim
    assert idx_owners_kvh2[0].record_elems == 2 * index_dim

    low_workload = make_workload(
        "decode", batch=batch_size, tp=tp_degree, context=ctx_low
    )
    delta_kvh1_gb = measure_kv_context_delta_gb(
        profile_kvh1, low_workload, ctx_high, chip_spec
    )
    delta_kvh2_gb = measure_kv_context_delta_gb(
        profile_kvh2, low_workload, ctx_high, chip_spec
    )
    expected_extra_index_gb = (delta_tokens * index_dim * 1.0) / BYTES_PER_GB
    assert (delta_kvh2_gb - delta_kvh1_gb) == pytest.approx(
        expected_extra_index_gb, abs=2.0 * gb_rounding_bound
    )

    high_workload = replace(low_workload, context=ctx_high)
    per_op_kvh1 = scope_map(
        advisor.advise(profile_kvh1, high_workload, chip_spec).scopes
    )["per_op"]
    per_op_kvh2 = scope_map(
        advisor.advise(profile_kvh2, high_workload, chip_spec).scopes
    )["per_op"]
    assert per_op_kvh2.hbm_us > per_op_kvh1.hbm_us

    unit_preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=1, ep=1),
        prefill=models.ParallelLayout(tp=1, ep=1),
    )
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile_kvh1.name, unit_preset)
    monkeypatch.setitem(regimes.DEPLOYMENT_PRESETS, profile_kvh2.name, unit_preset)
    handoff_kvh1 = advisor.advise_regimes(profile_kvh1, chip_spec).disagg_handoff
    handoff_kvh2 = advisor.advise_regimes(profile_kvh2, chip_spec).disagg_handoff
    assert handoff_kvh1 is not None
    assert handoff_kvh2 is not None
    expected_wire_delta_mb = (
        num_layers * constants.DEFAULT_PREFILL_ISL * index_dim * 1.0
    ) / 1_000_000.0
    assert (handoff_kvh2.kv_wire_mb - handoff_kvh1.kv_wire_mb) == pytest.approx(
        expected_wire_delta_mb, abs=2.0 * ROUND_HALF_UNIT_HANDOFF_MB
    )


@pytest.mark.parametrize(
    "bad_ced_boundary",
    [
        pytest.param("bad", id="str"),
        pytest.param(True, id="bool_true"),
        pytest.param(False, id="bool_false"),
        pytest.param(1.5, id="float"),
        pytest.param(-1, id="neg1"),
        pytest.param(4, id="oob"),
    ],
)
def test_hf_csa_ced_boundary_rejects_malformed_scalars_with_arch_error(
    bad_ced_boundary: object,
) -> None:
    """Reject invalid HF CSA ced_boundary values with UnsupportedArchitectureError."""
    config = make_hf_config("csa", num_layers=4)
    cast("dict[str, object]", config["text_config"])["ced_boundary"] = bad_ced_boundary
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(config, name="bad-ced-boundary")


@pytest.mark.parametrize(
    ("apply_invalid_override", "finalize_match", "validate_match"),
    [
        pytest.param(
            lambda profile: replace(profile, dcp_span=cast("constants.DcpSpan", "bad")),
            "dcp_span",
            r"^Invalid parallelism, layers, or dtype$",
            id="dcp_span-bad",
        ),
        pytest.param(
            lambda profile: replace(profile, o_groups=0),
            "o_groups",
            r"^Dimensions and parallelism must be >= 1$",
            id="o_groups-zero",
        ),
        pytest.param(
            lambda profile: replace(profile, o_lora_rank=-1),
            "o_lora_rank",
            r"^Dimensions and parallelism must be >= 1$",
            id="o_lora_rank-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, expert_weight_block_k=-1),
            "expert_weight_block_k",
            r"^Dimensions and parallelism must be >= 1$",
            id="expert_weight_block_k-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, ced_boundary=-1),
            "ced_boundary",
            r"^Dimensions and parallelism must be >= 1$",
            id="ced_boundary-neg1",
        ),
        pytest.param(
            lambda profile: replace(profile, ced_boundary=profile.num_layers),
            "ced_boundary",
            r"^Invalid parallelism, layers, or dtype$",
            id="ced_boundary-oob",
        ),
    ],
)
def test_finalize_and_validate_reject_invalid_sparse_o_lora_and_ced_fields(
    apply_invalid_override: Callable[[models.ModelProfile], models.ModelProfile],
    finalize_match: str,
    validate_match: str,
) -> None:
    """Verify finalize_model_profile and validate_advise_inputs reject bad fields."""
    valid_profile = make_profile(
        "direct-scalar-bounds",
        num_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
    )
    bad_profile = apply_invalid_override(valid_profile)
    workload = make_workload("decode", batch=8, tp=4, context=2048)
    with pytest.raises(errors.MegakernelConfigError, match=finalize_match):
        models.finalize_model_profile(bad_profile)
    with pytest.raises(errors.MegakernelConfigError, match=validate_match):
        vmem.validate_advise_inputs(bad_profile, workload)


def _assert_sparse_attention_legacy_vpu_ops(vpu_chip: specs.ChipSpec) -> None:
    """Verify QSA, CSA, and MSA sparse attention charge legacy-DSA VPU ops."""
    decode_workload = make_workload(
        "decode",
        batch=4,
        tp=1,
        context=4096,
        dispatch_regime="zero_floor",
    )
    num_layers = 4
    hidden_size = 512
    intermediate_size = 1024
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    select_tokens = 512
    index_heads = 4
    index_dim = 128
    dense_baseline = make_profile(
        "dense-vpu-baseline",
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        weight_dtype="bf16",
        kv_dtype="bf16",
    )
    dense_base_us = scope_map(
        advisor.evaluate_scopes(dense_baseline, decode_workload, vpu_chip)
    )["per_op"].compute_us

    csa_kv_owners = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=2.0,
            record_elems=256,
            elem_bytes=float(constants.BF16_BYTES),
            replication="per_rank",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    csa_index_owners = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=index_dim,
            elem_bytes=1.0,
            replication="per_rank",
            users=(layer_idx,),
        )
        for layer_idx in range(num_layers)
    )
    sparse_cases: tuple[tuple[str, specs.SparseAttnSpec, float, int, int], ...] = (
        (
            "qsa",
            make_sparse_spec(
                kind="qsa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_kv_heads=1,
                index_dim=index_dim,
            ),
            4096.0,
            select_tokens,
            2 * head_dim,
        ),
        (
            "csa",
            make_sparse_spec(
                kind="csa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_kv_heads=1,
                index_dim=index_dim,
                kv_owners=csa_kv_owners,
                index_owners=csa_index_owners,
            ),
            4096.0,
            select_tokens // 2,
            256,
        ),
        (
            "msa",
            make_sparse_spec(
                kind="msa",
                window_tokens=0,
                select_tokens=select_tokens,
                index_heads=index_heads,
                index_kv_heads=1,
                index_dim=index_dim,
            ),
            4096.0,
            select_tokens,
            2 * head_dim,
        ),
    )
    active_tokens = decode_workload.batch
    sel_pad = (
        math.ceil(select_tokens / constants.ATTN_TILE_TOKENS)
        * constants.ATTN_TILE_TOKENS
    )
    for kind_name, sparse_spec, scanned_records, gather_vecs, vec_elems in sparse_cases:
        sparse_profile = make_profile(
            f"{kind_name}-vpu-test",
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            weight_dtype="bf16",
            kv_dtype="bf16",
            sparse_attn=sparse_spec,
        )
        sparse_per_op = scope_map(
            advisor.evaluate_scopes(sparse_profile, decode_workload, vpu_chip)
        )["per_op"]
        scanned_local = float(num_layers) * scanned_records
        radix_ops = (
            constants.INDEXER_RADIX_PASSES
            * constants.INDEXER_RADIX_PASS_VEC_OPS
            * float(active_tokens)
            * scanned_local
        )
        pre_extra_ops = (
            constants.INDEXER_HEAD_REDUCE_VEC_OPS * index_heads
            + constants.INDEXER_SCALE_VEC_OPS
        ) * float(active_tokens) * scanned_local + radix_ops
        gather_vec_pad = (
            math.ceil(gather_vecs / constants.ATTN_TILE_TOKENS)
            * constants.ATTN_TILE_TOKENS
        )
        vec_elem_pad = (
            math.ceil(vec_elems / constants.ATTN_TILE_TOKENS)
            * constants.ATTN_TILE_TOKENS
        )
        unpack_ops = (
            float(num_layers)
            * float(active_tokens)
            * constants.DSA_UNPACK_MASK_VEC_OPS
            * gather_vec_pad
            * vec_elem_pad
        )
        dsa_ops = unpack_ops + float(num_layers) * float(active_tokens) * (
            constants.DSA_SOFTMAX_VEC_OPS * num_heads * sel_pad
            + constants.DSA_OUTPUT_RESCALE_VEC_OPS * num_heads * head_dim
        )
        expected_vpu_us = (
            dense_base_us
            + ((pre_extra_ops + dsa_ops) / vpu_chip.vector_f32_ops_per_s) * 1e6
        )
        assert sparse_per_op.compute_us > dense_base_us
        assert sparse_per_op.compute_us == pytest.approx(
            expected_vpu_us, abs=2.0 * ROUND_HALF_UNIT_US
        )


def test_sparse_attention_charges_legacy_vpu_and_ced_pricing_vs_vmem_rows() -> None:
    """Verify sparse attention VPU ops use legacy constants and CED splits VMEM rows."""
    vpu_chip = make_chip(
        "vpu",
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    _assert_sparse_attention_legacy_vpu_ops(vpu_chip)

    ced_layers = 40
    ced_boundary = 20
    window_tokens = 128
    prefill_isl = 32768
    chunk_size = 1024
    ced_profile = make_profile(
        "ced-chunked-vmem-test",
        num_layers=ced_layers,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=4096,
        weight_dtype="bf16",
        kv_dtype="bf16",
        ced_boundary=ced_boundary,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=window_tokens,
            window_bytes_per_token=1024.0,
            window_layers=tuple(range(ced_layers)),
            select_tokens=0,
        ),
    )
    chunk_full = make_workload(
        "prefill",
        batch=1,
        tp=1,
        isl=prefill_isl,
        chunk_size=chunk_size,
        execution="full",
        dispatch_regime="zero_floor",
    )
    chunk_ced = replace(chunk_full, execution="ced")
    mxu_chip = make_chip("mxu")
    full_mxu = scope_map(advisor.evaluate_scopes(ced_profile, chunk_full, mxu_chip))[
        "per_op"
    ]
    ced_mxu = scope_map(advisor.evaluate_scopes(ced_profile, chunk_ced, mxu_chip))[
        "per_op"
    ]
    amortized_dec_rows = chunk_size * (window_tokens / prefill_isl)
    expected_ced_scale = (
        ced_boundary * chunk_size + (ced_layers - ced_boundary) * amortized_dec_rows
    ) / (ced_layers * chunk_size)
    assert ced_mxu.compute_us == pytest.approx(
        expected_ced_scale * full_mxu.compute_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    tight_chip = make_chip()
    tight_full_ws = scope_map(
        advisor.evaluate_scopes(
            ced_profile, replace(chunk_full, vmem_budget_mib=12.0), tight_chip
        )
    )["whole_step"]
    tight_ced_ws = scope_map(
        advisor.evaluate_scopes(
            ced_profile, replace(chunk_ced, vmem_budget_mib=12.0), tight_chip
        )
    )["whole_step"]
    assert tight_ced_ws.max_vmem_tokens == tight_full_ws.max_vmem_tokens < chunk_size
    assert tight_ced_ws.num_vmem_splits == tight_full_ws.num_vmem_splits > 1

    pp2_full = replace(chunk_full, pp=2)
    pp2_ced = replace(chunk_ced, pp=2)
    pp2_full_scopes = advisor.evaluate_scopes(ced_profile, pp2_full, mxu_chip)
    pp2_ced_scopes = advisor.evaluate_scopes(ced_profile, pp2_ced, mxu_chip)
    pp2_full_per_op = scope_map(pp2_full_scopes)["per_op"]
    pp2_ced_per_op = scope_map(pp2_ced_scopes)["per_op"]
    assert pp2_ced_per_op.compute_us == pytest.approx(
        pp2_full_per_op.compute_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    pp2_full_totals = roofline.evaluate_pipeline_stage_totals(
        ced_profile, pp2_full, mxu_chip, pp2_full_scopes
    )["per_op"]
    pp2_ced_totals = roofline.evaluate_pipeline_stage_totals(
        ced_profile, pp2_ced, mxu_chip, pp2_ced_scopes
    )["per_op"]
    expected_stage1_scale = amortized_dec_rows / chunk_size
    assert (
        pp2_ced_totals.e2e_bound_us - pp2_ced_per_op.step_bound_us
    ) == pytest.approx(
        expected_stage1_scale
        * (pp2_full_totals.e2e_bound_us - pp2_full_per_op.step_bound_us),
        abs=4.0 * ROUND_HALF_UNIT_US,
    )


def test_relocated_hf_msa_and_half_depth_ced_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify relocated HF MSA block sizing and model-type CED boundary defaults."""
    msa_cfg: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 8,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_block_size": 128,
            "sparse_topk_blocks": 4,
            "sparse_init_block": 2,
            "sparse_local_block": 3,
            "sparse_num_index_heads": 4,
            "sparse_index_dim": 128,
        },
    }
    msa_profile = models.parse_hf_config_profile(msa_cfg, name="msa-init-block-test")
    assert msa_profile.sparse_attn is not None
    assert msa_profile.sparse_attn.window_tokens == 0
    assert msa_profile.sparse_attn.select_tokens == 5 * 128

    bad_msa_cfg = {
        **msa_cfg,
        "sparse_attention_config": {
            **cast("dict[str, object]", msa_cfg["sparse_attention_config"]),
            "sparse_block_size": 0,
        },
    }
    with pytest.raises(models.UnsupportedArchitectureError, match="sparse_block_size"):
        models.parse_hf_config_profile(bad_msa_cfg, name="msa-bad-block-size")

    monkeypatch.setattr(
        models,
        "SUPPORTED_MODEL_TYPES",
        models.SUPPORTED_MODEL_TYPES | {"deepseek_v41"},
    )
    half_depth_cfg = make_hf_config("csa", num_layers=40, sliding_window=128)
    half_depth_cfg["model_type"] = "deepseek_v41"
    cast("dict[str, object]", half_depth_cfg["text_config"])["model_type"] = (
        "deepseek_v41"
    )
    half_depth_profile = models.parse_hf_config_profile(
        half_depth_cfg, name="dsv41-ced-default"
    )
    expected_half_depth_ced = 20
    assert half_depth_profile.ced_boundary == expected_half_depth_ced

    non_half_cfg = make_hf_config("csa", num_layers=40, sliding_window=128)
    non_half_profile = models.parse_hf_config_profile(
        non_half_cfg, name="generic-csa-ced-default"
    )
    assert non_half_profile.ced_boundary == 0


def test_int4_owner_record_bytes_distinguish_csa_compressed_and_msa_pages() -> None:
    """Charge 1-vector 4-bit scales for CSA compressed owners and 128 for MSA pages."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    int4_csa = advisor.resolve_model_profile(
        csa_profile, kv_dtype="int4_per_token_head"
    )
    workload = make_workload("decode", batch=4, tp=1, context=4096)
    compressed_kv_owner = replace(csa_spec.kv_owners[0], elem_bytes=None)
    expected_record_tokens = 2.0
    expected_record_elems = 512
    assert compressed_kv_owner.record_tokens == expected_record_tokens
    assert compressed_kv_owner.record_elems == expected_record_elems
    kv_cfg = ("int4_per_token_head", 0.5, 1, 1, False)
    idx_cfg = ("int4_per_token_head", 0.5, 1, 1, True)
    compressed_bytes = roofline.owner_record_bytes(
        compressed_kv_owner, int4_csa, workload, kv_cfg
    )
    expected_csa_kv_bytes = (
        512 * 0.5 + 4.0 + constants.INT4_SCALE_PAGE_BYTES_PER_TOK * 1.0
    )
    assert compressed_bytes == pytest.approx(expected_csa_kv_bytes)

    compressed_idx_owner = make_cache_owner(
        layer=2,
        record_tokens=4.0,
        record_elems=128,
        elem_bytes=None,
        record_overhead_bytes=4.0,
        replication="per_rank",
        users=(2, 3),
    )
    idx_bytes = roofline.owner_record_bytes(
        compressed_idx_owner, int4_csa, workload, idx_cfg
    )
    expected_idx_bytes = (
        128 * 0.5 + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES * 1.0 + 4.0
    )
    assert idx_bytes == pytest.approx(expected_idx_bytes)

    msa_profile = make_profile(
        "msa-128vec-int4-page",
        num_layers=2,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype="int4_per_token_head",
        sparse_attn=make_sparse_spec(
            kind="msa", window_tokens=0, select_tokens=512, index_heads=0, index_dim=0
        ),
    )
    tile_tokens = constants.ATTN_TILE_TOKENS
    msa_owner = make_cache_owner(
        layer=0,
        record_tokens=float(tile_tokens),
        record_elems=tile_tokens * 2 * 128,
        elem_bytes=None,
        record_overhead_bytes=0.0,
        replication="kv_head_group",
        users=(0,),
    )
    msa_bytes = roofline.owner_record_bytes(
        msa_owner, msa_profile, workload, ("int4_per_token_head", 0.5, 1, 2, False)
    )
    expected_msa_bytes = (tile_tokens * 2 * 128 * 0.5) * 2 + (
        constants.INT4_SCALE_PAGE_BYTES_PER_TOK * float(tile_tokens)
    )
    assert msa_bytes == pytest.approx(expected_msa_bytes)


def _ring_hbm_diff_gb(
    profile: models.ModelProfile,
    workload: advisor.WorkloadSpec,
    chip: specs.ChipSpec,
) -> float:
    """Return `hbm_used_gb` delta attributable to CSA KV owner ring buffers."""
    assert profile.sparse_attn is not None
    no_ring_profile = models.finalize_model_profile(
        replace(
            profile,
            name=f"{profile.name}-no-ring",
            sparse_attn=replace(profile.sparse_attn, kv_owner_ring_bytes_per_req=0),
        )
    )
    return (
        advisor.advise(profile, workload, chip).hbm_used_gb
        - advisor.advise(no_ring_profile, workload, chip).hbm_used_gb
    )


def test_csa_ring_buffer_mqa_multihead_and_sharding() -> None:
    """Verify CSA ring bytes distinguish MQA vs GQA and shard across TP, PCP, PP."""
    multihead_cfg = make_hf_config(
        "csa",
        num_layers=8,
        text_overrides={
            "num_key_value_heads": 8,
            "kv_source_layer_ids": [0, 4],
            "index_source_layer_ids": [0, 4],
            "compress_ratios": [4, 4, 4, 4, 1, 1, 1, 1],
        },
    )
    multihead_profile = models.parse_hf_config_profile(
        multihead_cfg, name="csa-multihead-ring"
    )
    assert multihead_profile.sparse_attn is not None
    expected_ring_bytes = 2 * 8 * multihead_profile.head_dim * 4 * constants.FP32_BYTES
    assert (
        multihead_profile.sparse_attn.kv_owner_ring_bytes_per_req == expected_ring_bytes
    )

    mqa_cfg = make_hf_config(
        "csa",
        num_layers=8,
        text_overrides={
            "num_key_value_heads": 1,
            "o_lora_rank": 512,
            "o_groups": 4,
            "kv_source_layer_ids": [0, 4],
            "index_source_layer_ids": [0, 4],
            "compress_ratios": [4, 4, 4, 4, 1, 1, 1, 1],
        },
    )
    mqa_profile = models.parse_hf_config_profile(mqa_cfg, name="csa-mqa-ring")
    assert mqa_profile.sparse_attn is not None
    expected_mqa_ring_bytes = 1 * 1 * mqa_profile.head_dim * 4 * constants.FP32_BYTES
    assert (
        mqa_profile.sparse_attn.kv_owner_ring_bytes_per_req == expected_mqa_ring_bytes
    )

    tpu7x = make_chip()
    ring_batch = 16384
    base_w = make_workload("prefill", batch=ring_batch, isl=1, tp=1, pcp=1, pp=1)
    # AdvisorReport.hbm_used_gb rounds to 3 decimals; subtraction admits <= 2 units.
    hbm_gb_rounding_bound = 2.0 * (0.5 * 1e-3)
    expected_ring_gb = ring_batch * float(expected_ring_bytes) / BYTES_PER_GB
    assert _ring_hbm_diff_gb(multihead_profile, base_w, tpu7x) == pytest.approx(
        expected_ring_gb, abs=hbm_gb_rounding_bound
    )
    assert _ring_hbm_diff_gb(
        multihead_profile, replace(base_w, tp=4, pcp=2), tpu7x
    ) == pytest.approx(expected_ring_gb / (4.0 * 2.0), abs=hbm_gb_rounding_bound)
    assert _ring_hbm_diff_gb(
        multihead_profile, replace(base_w, pp=2), tpu7x
    ) == pytest.approx(0.0, abs=hbm_gb_rounding_bound)

    stage0_heavy_cfg = make_hf_config(
        "csa",
        num_layers=9,
        text_overrides={
            "num_key_value_heads": 8,
            "kv_source_layer_ids": [0, 5],
            "index_source_layer_ids": [0, 5],
            "compress_ratios": [4, 4, 4, 4, 4, 1, 1, 1, 1],
        },
    )
    stage0_heavy_profile = models.parse_hf_config_profile(
        stage0_heavy_cfg, name="csa-stage0-heavy-ring"
    )
    assert _ring_hbm_diff_gb(
        stage0_heavy_profile, replace(base_w, pp=2), tpu7x
    ) == pytest.approx(expected_ring_gb, abs=hbm_gb_rounding_bound)


def test_indexer_dims_vmem_k_proj_and_dsv41_unique_layers() -> None:
    """Verify MSA TP8 256-dim projection, CSA 38 indexer layers, and K-proj VMEM."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    csa_no_idx_profile = models.finalize_model_profile(
        replace(
            csa_profile,
            name="csa-no-indexer",
            sparse_attn=replace(csa_spec, index_heads=0, index_dim=0, index_owners=()),
        )
    )
    expected_unique_indexer_layers = 38
    expected_q_proj_params = (
        csa_spec.index_heads
        * csa_spec.index_dim
        * (csa_profile.q_lora_rank or csa_profile.hidden_size)
    )
    expected_k_proj_params = (
        len(csa_spec.index_owners)
        * csa_profile.hidden_size
        * (csa_spec.index_dim + csa_spec.index_heads)
    )
    observed_idx_params = roofline.compute_decoder_param_count(
        csa_profile
    ) - roofline.compute_decoder_param_count(csa_no_idx_profile)
    assert observed_idx_params == (
        expected_unique_indexer_layers * expected_q_proj_params + expected_k_proj_params
    )

    msa_layers = 32
    msa_hidden = 4096
    msa_profile = make_profile(
        "msa-tp8-proj",
        num_layers=msa_layers,
        hidden_size=msa_hidden,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        weight_dtype="fp8",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=0,
            select_tokens=512,
            index_heads=8,
            index_kv_heads=1,
            index_dim=128,
        ),
    )
    msa_no_idx_profile = models.finalize_model_profile(
        replace(
            msa_profile,
            name="msa-tp8-no-idx",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", msa_profile.sparse_attn),
                index_heads=0,
                index_dim=0,
            ),
        )
    )
    tpu7x = make_chip()
    tp8_w = make_workload("decode", batch=4, tp=8)
    msa_tp8_idx_weight_gb = (
        scope_map(advisor.evaluate_scopes(msa_profile, tp8_w, tpu7x))[
            "per_op"
        ].step_weight_gb
        - scope_map(advisor.evaluate_scopes(msa_no_idx_profile, tp8_w, tpu7x))[
            "per_op"
        ].step_weight_gb
    )
    expected_msa_tp8_dims = 256.0
    expected_msa_tp8_idx_gb = (
        msa_layers
        * expected_msa_tp8_dims
        * msa_hidden
        * constants.DTYPE_BYTES["fp8"]
        / BYTES_PER_GB
    )
    assert msa_tp8_idx_weight_gb == pytest.approx(
        expected_msa_tp8_idx_gb, abs=2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    )

    msa_kvh4 = models.finalize_model_profile(
        replace(
            msa_profile,
            name="msa-vmem-kvh4",
            sparse_attn=replace(msa_profile.sparse_attn, index_kv_heads=4),
        )
    )
    decode_w = make_workload("decode", batch=4, tp=8)
    vmem_1 = vmem.compute_per_token_vmem_bytes(msa_profile, decode_w)
    vmem_4 = vmem.compute_per_token_vmem_bytes(msa_kvh4, decode_w)
    assert (
        vmem_4["attn_scratch_bytes"] - vmem_1["attn_scratch_bytes"]
        == 3 * 128 * constants.BF16_BYTES
    )


def _assert_strict_sparse_cli_and_preset_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI execution flags, preset key allowlists, and HF frequency guards."""
    with pytest.raises(errors.MegakernelConfigError, match="ced"):
        cli.main(
            [
                "--model",
                "glm-5.2",
                "--phase",
                "prefill",
                "--execution",
                "ced",
            ]
        )

    for bad_phase in ("decode", "verify"):
        with pytest.raises(errors.MegakernelConfigError, match="--execution"):
            cli.main(
                [
                    "--model",
                    "qwen3.5-397b",
                    "--phase",
                    bad_phase,
                    "--execution",
                    "ced",
                ]
            )
    assert "--execution" in cli.FLAG_APPLICABILITY_TABLE["calibrate"]
    with pytest.raises(SystemExit):
        cli.main(
            [
                "calibrate",
                "--model",
                "qwen3.5-397b",
                "--trace",
                "tests/megakernel/data/advisor/calibrate_sample.json",
                "--out",
                "/dev/null",
                "--execution",
                "ced",
            ]
        )

    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    write_single_preset_json(tmp_path, {"sparse_attn": {"kind": "qsa", "typo_key": 1}})
    with pytest.raises(errors.MegakernelConfigError, match="Unknown"):
        models.load_model_presets()
    write_single_preset_json(
        tmp_path,
        {
            "sparse_attn": {
                "kind": "csa",
                "kv_owners": [{"layer": 0, "typo_key": 1}],
            }
        },
    )
    with pytest.raises(errors.MegakernelConfigError, match="Unknown"):
        models.load_model_presets()

    neg_ced_cfg = {
        "model_type": "qwen3_5_moe_text",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "ced_boundary": -1,
    }
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(neg_ced_cfg, name="neg-ced-dense")

    zero_freq_cfg = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_block_size": 128,
            "sparse_topk_blocks": 4,
            "sparse_attention_freq": [0, 0, 0, 0],
        },
    }
    with pytest.raises(models.UnsupportedArchitectureError, match="cannot be all zero"):
        models.parse_hf_config_profile(zero_freq_cfg, name="zero-freq-msa")


def test_ced_ownership_rows_fail_closed_and_strict_sparse_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ownership-derived CED rows, fail-closed guards, and strict validation."""
    full_kv_only = make_profile(
        "csa-nonwindow-full-kv-ced",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=128,
        ced_boundary=2,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=0,
            select_tokens=256,
            kv_owners=(
                make_cache_owner(
                    layer=0,
                    record_tokens=1.0,
                    record_elems=512,
                    elem_bytes=1.0,
                    users=(0, 1),
                ),
                make_cache_owner(
                    layer=2,
                    record_tokens=1.0,
                    record_elems=512,
                    elem_bytes=1.0,
                    users=(2,),
                ),
                make_cache_owner(
                    layer=3,
                    record_tokens=1.0,
                    record_elems=512,
                    elem_bytes=1.0,
                    users=(3,),
                ),
            ),
        ),
    )
    assert not vmem.ced_has_potential_row_reduction(full_kv_only)
    with pytest.raises(errors.MegakernelConfigError, match="zero CED savings"):
        vmem.validate_advise_inputs(
            full_kv_only, make_workload("prefill", execution="ced", isl=4096)
        )

    mixed_owner_user = models.finalize_model_profile(
        replace(
            full_kv_only,
            name="csa-nonwindow-owner-and-user",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", full_kv_only.sparse_attn),
                kv_owners=(
                    make_cache_owner(
                        layer=0,
                        record_tokens=1.0,
                        record_elems=512,
                        elem_bytes=1.0,
                        users=(0, 1),
                    ),
                    make_cache_owner(
                        layer=2,
                        record_tokens=1.0,
                        record_elems=512,
                        elem_bytes=1.0,
                        users=(2, 3),
                    ),
                ),
            ),
        )
    )
    prefill_isl = 4096
    assert vmem.ced_has_potential_row_reduction(mixed_owner_user)
    assert (
        vmem.ced_decoder_rows_for_layer(mixed_owner_user, 1, prefill_isl) == prefill_isl
    )
    assert (
        vmem.ced_decoder_rows_for_layer(mixed_owner_user, 2, prefill_isl) == prefill_isl
    )
    assert vmem.ced_decoder_rows_for_layer(mixed_owner_user, 3, prefill_isl) == 1

    with pytest.raises(errors.MegakernelConfigError, match="kind='csa'"):
        specs.SparseAttnSpec(kind="csa")

    with pytest.raises(errors.MegakernelConfigError, match="index_kv_heads"):
        make_sparse_spec(kind="msa", index_heads=4, index_kv_heads=8, index_dim=128)

    base_hf = make_hf_config("csa", num_layers=4)
    collision_cfg = {
        **base_hf,
        "text_config": {
            **cast("dict[str, object]", base_hf["text_config"]),
            "indexer_budget": 1024,
        },
    }
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Conflicting sparse attention specs"
    ):
        models.parse_hf_config_profile(collision_cfg, name="qsa-csa-collision")

    qsa_msa_collision = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "indexer_budget": 1024,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_block_size": 128,
            "sparse_topk_blocks": 4,
        },
    }
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Conflicting sparse attention specs"
    ):
        models.parse_hf_config_profile(qsa_msa_collision, name="qsa-msa-collision")

    bad_cand_cfg = make_hf_config(
        "csa", num_layers=4, text_overrides={"candidate_source_layer_id": 4}
    )
    with pytest.raises(
        models.UnsupportedArchitectureError, match="candidate_source_layer_id"
    ):
        models.parse_hf_config_profile(bad_cand_cfg, name="csa-oob-cand")

    zero_ratios_cfg = make_hf_config(
        "csa", num_layers=4, text_overrides={"compress_ratios": [0, 0, 0, 0]}
    )
    with pytest.raises(models.UnsupportedArchitectureError, match="compress_ratios"):
        models.parse_hf_config_profile(zero_ratios_cfg, name="csa-zero-ratios")

    _assert_strict_sparse_cli_and_preset_guards(tmp_path, monkeypatch)


def test_csa_dcp_prefill_vs_kv_split_and_mixed_pcp_clamp() -> None:
    """Allow CSA prefill with dcp>1, reject kv_split>1, and clamp mixed PCP ring."""
    csa_profile, _ = build_csa_shared_owner_profile()
    tpu7x = make_chip()
    prefill_dcp4 = make_workload("prefill", batch=1, isl=4096, tp=4, dcp=4)
    vmem.validate_advise_inputs(csa_profile, prefill_dcp4, tpu7x)

    decode_kv_split = make_workload(
        "decode", batch=4, tp=4, dcp=1, kv_split=4, context=4096
    )
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        vmem.validate_advise_inputs(csa_profile, decode_kv_split, tpu7x)

    window_profile = make_profile(
        "mixed-pcp-clamp",
        num_layers=4,
        hidden_size=512,
        num_attention_heads=4,
        num_kv_heads=4,
        head_dim=128,
        dcp_span="kv_heads",
        sparse_attn=make_sparse_spec(
            kind="msa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
    )
    mixed_w = make_workload(
        "mixed", batch=2, isl=1024, chunk_size=8192, tp=4, pcp=4, dcp=4
    )
    zero_lat_chip = make_chip(
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    no_win_profile = models.finalize_model_profile(
        replace(
            window_profile,
            name="mixed-pcp-clamp-no-win",
            sparse_attn=replace(
                cast("specs.SparseAttnSpec", window_profile.sparse_attn),
                window_tokens=0,
                window_bytes_per_token=0.0,
            ),
        )
    )
    window_per_op = scope_map(
        advisor.evaluate_scopes(window_profile, mixed_w, zero_lat_chip)
    )["per_op"]
    no_win_per_op = scope_map(
        advisor.evaluate_scopes(no_win_profile, mixed_w, zero_lat_chip)
    )["per_op"]
    expected_kv_ring_per_tok = (
        4
        * (constants.ATTN_TILE_TOKENS * 2 * 128 * constants.DTYPE_BYTES["fp8"])
        / float(constants.ATTN_TILE_TOKENS)
    )
    pcp_ring_tokens = (4 - 1) * (8192 // 4)
    expected_window_tokens = min(2.0 * 128.0, float(pcp_ring_tokens))
    expected_window_ring_bytes = expected_window_tokens * (4 * 1024.0 * (1.0 / 4.0))
    expected_ring_bytes = (
        pcp_ring_tokens * expected_kv_ring_per_tok + expected_window_ring_bytes
    )
    local_mixed_tokens = mixed_w.batch + mixed_w.chunk_size // mixed_w.pcp
    token_residual_bytes = (
        local_mixed_tokens * window_profile.hidden_size * float(constants.BF16_BYTES)
    )
    num_ar = window_profile.ar_slots_per_layer * window_profile.num_layers
    ar_s = num_ar * (
        2.0
        * (mixed_w.tp - 1)
        / mixed_w.tp
        * token_residual_bytes
        / zero_lat_chip.ici_link_bw_bytes_per_s
        + 2.0 * token_residual_bytes / zero_lat_chip.hbm_bw_bytes_per_s
    )
    dcp_wire_bytes = (
        window_profile.num_layers
        * (mixed_w.dcp - 1)
        * mixed_w.batch
        * (window_profile.num_attention_heads // mixed_w.tp)
        * (
            float(constants.BF16_BYTES) * window_profile.head_dim
            + float(constants.FP32_BYTES)
            * (window_profile.head_dim + constants.LSE_SCALARS_PER_HEAD)
        )
    )
    dcp_s = dcp_wire_bytes / zero_lat_chip.ici_egress_bw_bytes_per_s
    expected_comm_us = (
        ar_s + dcp_s + expected_ring_bytes / zero_lat_chip.ici_link_bw_bytes_per_s
    ) * 1e6
    assert window_per_op.comm_us == pytest.approx(
        expected_comm_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    assert (window_per_op.comm_us - no_win_per_op.comm_us) == pytest.approx(
        (expected_window_ring_bytes / zero_lat_chip.ici_link_bw_bytes_per_s) * 1e6,
        abs=2.0 * ROUND_HALF_UNIT_US,
    )


def test_hf_msa_sparse_disable_index_value_accepts_bool_or_binary_sequence() -> None:
    """Verify MSA sparse_disable_index_value accepts bool or 0/1 sequence only."""

    def _msa_cfg(disable_value: object) -> dict[str, object]:
        """Build a minimal MSA HF config with the given disable_index_value."""
        return {
            "model_type": "qwen3_5_moe",
            "num_hidden_layers": 4,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sparse_attention_config": {
                "use_sparse_attention": True,
                "sparse_block_size": 128,
                "sparse_topk_blocks": 4,
                "sparse_disable_index_value": disable_value,
            },
        }

    for valid_value in (True, False, [1, 1, 0, 1]):
        profile = models.parse_hf_config_profile(
            _msa_cfg(valid_value), name="msa-valid-disable-index"
        )
        assert profile.sparse_attn is not None
        assert profile.sparse_attn.kind == "msa"

    for bad_value in ([2], [-1], [], [True], "true", 1.5, 1):
        with pytest.raises(
            models.UnsupportedArchitectureError,
            match="sparse_disable_index_value",
        ):
            models.parse_hf_config_profile(
                _msa_cfg(bad_value), name="msa-bad-disable-index"
            )
