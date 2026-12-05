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
"""Shared helpers and fixtures for megakernel advisor test suites."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Literal, TypedDict, Unpack

from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, specs, verdict

DEFAULT_MAX_CORE_RANK = max(constants.CORE_LIMITS.verified_ranks)
DEFAULT_DECODE_REPLICA_BATCH = 16
DEFAULT_PREFILL_REPLICA_BATCH = 1
ADVISOR_DATA_DIR = Path(__file__).resolve().parent / "data" / "advisor"
HF_CONFIG_DIR = ADVISOR_DATA_DIR / "hf_configs"
UNBOUNDED_RATE = 1e30
BYTES_PER_GB = verdict.BYTES_PER_GB
# 2-decimal rounding of reported microsecond fields (`verdict.ROUND_US_DECIMALS`).
ROUND_HALF_UNIT_US = 0.5 * 10.0 ** (-verdict.ROUND_US_DECIMALS)
# 4-decimal rounding of `step_weight_gb` and `critical_weight_gb` in `roofline.py`.
ROUND_HALF_UNIT_WEIGHT_GB = 0.00005
# 3-decimal rounding of `ScopeEstimate.act_hbm_mb`.
ROUND_HALF_UNIT_ACT_MB = 0.0005


def minimal_valid_core_layout(
    layout: advisor.ParallelLayout,
    *,
    max_rank: int = DEFAULT_MAX_CORE_RANK,
) -> advisor.ParallelLayout:
    """Return a valid core-sized layout preserving EP/DP coupling.

    Returns:
        `ParallelLayout` clamped to `max_rank` with valid DP when `tp % ep != 0`.
    """
    tp_ranks = min(layout.tp, max_rank)
    ep_ranks = min(layout.ep, max_rank)
    dp_ranks = layout.dp if tp_ranks % max(1, ep_ranks) != 0 else 1
    return advisor.ParallelLayout(
        tp=tp_ranks,
        ep=ep_ranks,
        dp=dp_ranks,
        pp=1,
        dcp=1,
        pcp=1,
    )


class PresetWorkloadOverrides(TypedDict, total=False):
    """Optional keyword overrides accepted by `build_preset_workload`."""

    per_replica_batch: int | None
    use_decode_layout: bool
    batch: int | None
    isl: int | None
    osl: int | None
    context: int | None
    spec_tokens: int | None
    chunk_size: int | None
    pp: int | None
    pcp: int | None
    layer_groups: tuple[int, ...] | None


def build_preset_workload(
    model_slug: str,
    phase: advisor.Phase,
    **overrides: Unpack[PresetWorkloadOverrides],
) -> advisor.WorkloadSpec:
    """Build a DP-aligned WorkloadSpec projected from a shipped deployment preset.

    Returns:
        Configured `WorkloadSpec` instance with layout and explicit overrides applied
        verbatim.
    """
    unknown_keys = set(overrides) - set(PresetWorkloadOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected workload overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    per_replica_batch = overrides.get("per_replica_batch")
    use_decode_layout = overrides.get("use_decode_layout", False)
    batch = overrides.get("batch")
    isl = overrides.get("isl")
    osl = overrides.get("osl")
    context = overrides.get("context")
    spec_tokens = overrides.get("spec_tokens")
    chunk_size = overrides.get("chunk_size")
    pp_override = overrides.get("pp")
    pcp = overrides.get("pcp")
    layer_groups = overrides.get("layer_groups")
    if batch is not None and per_replica_batch is not None:
        msg = "Pass at most one of batch and per_replica_batch"
        raise ValueError(msg)
    preset = advisor.DEPLOYMENT_PRESETS[model_slug]
    layout = (
        preset.decode
        if use_decode_layout or phase in ("decode", "verify")
        else preset.prefill
    )
    replica_batch = (
        per_replica_batch
        if per_replica_batch is not None
        else (
            DEFAULT_PREFILL_REPLICA_BATCH
            if phase == "prefill"
            else DEFAULT_DECODE_REPLICA_BATCH
        )
    )
    resolved_batch = (
        specs.align_batch_to_dp(batch, layout.dp)
        if batch is not None
        else replica_batch * layout.dp
    )
    default_spec_tokens = (
        (
            layout.spec_tokens
            or preset.decode.spec_tokens
            or constants.DEFAULT_SPEC_TOKENS
        )
        if phase in ("verify", "mixed")
        else 0
    )
    base = advisor.WorkloadSpec(
        phase=phase,
        batch=resolved_batch,
        spec_tokens=default_spec_tokens,
    ).with_layout(layout)
    return dataclasses.replace(
        base,
        isl=base.isl if isl is None else isl,
        osl=base.osl if osl is None else osl,
        context=base.context if context is None else context,
        spec_tokens=base.spec_tokens if spec_tokens is None else spec_tokens,
        chunk_size=base.chunk_size if chunk_size is None else chunk_size,
        pp=base.pp if pp_override is None else pp_override,
        pcp=base.pcp if pcp is None else pcp,
        layer_groups=base.layer_groups if layer_groups is None else layer_groups,
    )


def scope_by_name(
    report_or_scopes: advisor.AdvisorReport | tuple[advisor.ScopeEstimate, ...],
    scope_name: str,
) -> advisor.ScopeEstimate:
    """Return the ScopeEstimate matching scope_name from a report or scope tuple."""
    scopes = (
        report_or_scopes.scopes
        if isinstance(report_or_scopes, advisor.AdvisorReport)
        else report_or_scopes
    )
    return next(estimate for estimate in scopes if estimate.scope == scope_name)


def scope_map(
    report_or_scopes: advisor.AdvisorReport | tuple[advisor.ScopeEstimate, ...],
) -> dict[str, advisor.ScopeEstimate]:
    """Index ScopeEstimate records by scope name from a report or scope tuple."""
    scopes = (
        report_or_scopes.scopes
        if isinstance(report_or_scopes, advisor.AdvisorReport)
        else report_or_scopes
    )
    return {estimate.scope: estimate for estimate in scopes}


def load_all_hf_snapshots() -> dict[str, dict[str, object]]:
    """Load all checked-in HuggingFace config snapshots keyed by file stem."""
    return {
        snapshot_path.stem: json.loads(snapshot_path.read_text(encoding="utf-8"))
        for snapshot_path in sorted(HF_CONFIG_DIR.glob("*.json"))
    }


def load_preset_hf_snapshots() -> dict[str, dict[str, object]]:
    """Load checked-in HuggingFace config snapshots for shipped presets only."""
    return {
        slug: payload
        for slug, payload in load_all_hf_snapshots().items()
        if slug in models.MODEL_PRESETS
    }


def load_hf_snapshot(slug: str) -> dict[str, object]:
    """Load one checked-in HuggingFace config snapshot payload by model slug."""
    snapshot_payload = json.loads(
        (HF_CONFIG_DIR / f"{slug}.json").read_text(encoding="utf-8")
    )
    if not isinstance(snapshot_payload, dict):
        error_message = f"Expected dict snapshot payload for {slug!r}"
        raise TypeError(error_message)
    return snapshot_payload


def load_hf_snapshot_config(slug: str) -> dict[str, object]:
    """Return a deep copy of the HuggingFace config mapping for one model slug."""
    snapshot_payload = load_hf_snapshot(slug)
    config_mapping = snapshot_payload["config"]
    if not isinstance(config_mapping, dict):
        error_message = f"Expected dict config in snapshot {slug!r}"
        raise TypeError(error_message)
    return copy.deepcopy(config_mapping)


class ProfileOverrides(TypedDict, total=False):
    """Optional `ModelProfile` overrides accepted by `make_profile`."""

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    num_moe_layers: int
    num_attention_layers: int
    moe_intermediate_size: int
    num_experts: int
    top_k: int
    ar_slots_per_layer: int
    weight_dtype: str
    expert_dtype: str
    act_dtype: str
    weight_block_k: int
    expert_weight_block_k: int | None
    kv_dtype: str
    residual_streams: int
    dcp_span: constants.DcpSpan
    expert_act_dtype: str
    hyper_connection: specs.HyperConnectionSpec | None
    layer_families: tuple[str, ...]


def make_profile(
    name: str = "test-model",
    *,
    finalize: bool = True,
    **overrides: Unpack[ProfileOverrides],
) -> models.ModelProfile:
    """Build a synthetic `ModelProfile` fixture with optional field overrides."""
    unknown_keys = set(overrides) - set(ProfileOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected profile overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    profile = models.ModelProfile(
        name=name,
        num_layers=overrides.get("num_layers", 8),
        hidden_size=overrides.get("hidden_size", 4096),
        num_attention_heads=overrides.get("num_attention_heads", 32),
        num_kv_heads=overrides.get("num_kv_heads", 8),
        head_dim=overrides.get("head_dim", 128),
        intermediate_size=overrides.get("intermediate_size", 0),
        num_moe_layers=overrides.get("num_moe_layers", -1),
        num_attention_layers=overrides.get("num_attention_layers", 0),
        moe_intermediate_size=overrides.get("moe_intermediate_size", 0),
        num_experts=overrides.get("num_experts", 0),
        top_k=overrides.get("top_k", 0),
        ar_slots_per_layer=overrides.get("ar_slots_per_layer", 2),
        weight_dtype=overrides.get("weight_dtype", "fp8"),
        expert_dtype=overrides.get("expert_dtype", ""),
        act_dtype=overrides.get("act_dtype", ""),
        weight_block_k=overrides.get("weight_block_k", 0),
        expert_weight_block_k=overrides.get("expert_weight_block_k"),
        kv_dtype=overrides.get("kv_dtype", "fp8"),
        residual_streams=overrides.get("residual_streams", 1),
        dcp_span=overrides.get("dcp_span", "kv_heads"),
        expert_act_dtype=overrides.get("expert_act_dtype", ""),
        hyper_connection=overrides.get("hyper_connection"),
        layer_families=overrides.get("layer_families", ()),
    )
    return models.finalize_model_profile(profile) if finalize else profile


class WorkloadOverrides(TypedDict, total=False):
    """Optional `WorkloadSpec` overrides accepted by `make_workload`."""

    batch: int
    tp: int
    ep: int
    dp: int
    pp: int
    dcp: int
    pcp: int
    kv_split: int
    isl: int
    osl: int
    context: int
    chunk_size: int
    spec_tokens: int
    kv_page_size: int
    dispatch_regime: specs.DispatchRegime
    moe_mode: specs.MoEMode
    op_overhead_us: float


def make_workload(
    phase: advisor.Phase = "decode",
    **overrides: Unpack[WorkloadOverrides],
) -> advisor.WorkloadSpec:
    """Build a synthetic `WorkloadSpec` fixture with concise overrides."""
    unknown_keys = set(overrides) - set(WorkloadOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected workload overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    return specs.WorkloadSpec(
        phase=phase,
        batch=overrides.get("batch", 16),
        tp=overrides.get("tp", 8),
        ep=overrides.get("ep", 1),
        dp=overrides.get("dp", 1),
        pp=overrides.get("pp", 1),
        dcp=overrides.get("dcp", 1),
        pcp=overrides.get("pcp", 1),
        kv_split=overrides.get("kv_split", 1),
        isl=overrides.get("isl", 4096),
        osl=overrides.get("osl", 1024),
        context=overrides.get("context", 0),
        chunk_size=overrides.get("chunk_size", 0),
        spec_tokens=overrides.get("spec_tokens", 0),
        kv_page_size=overrides.get(
            "kv_page_size", constants.TURBOQUANT_DEFAULT_PAGE_SIZE
        ),
        dispatch_regime=overrides.get("dispatch_regime", "auto"),
        moe_mode=overrides.get("moe_mode", "masked_on_chip"),
        op_overhead_us=overrides.get("op_overhead_us", 0.0),
    )


class ChipOverrides(TypedDict, total=False):
    """Optional `ChipSpec` overrides accepted by `make_chip`."""

    bf16_flops_per_s: float
    fp8_flops_per_s: float
    int8_flops_per_s: float
    hbm_bw_bytes_per_s: float
    vector_f32_ops_per_s: float
    ici_link_bw_bytes_per_s: float
    ici_egress_bw_bytes_per_s: float


def make_chip(
    mode: Literal["default", "hbm", "mxu", "vpu"] = "default",
    **overrides: Unpack[ChipOverrides],
) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to HBM, MXU, or VPU bounds when requested."""
    unknown_keys = set(overrides) - set(ChipOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected chip overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    if mode == "hbm":
        chip_spec = dataclasses.replace(
            chip_spec,
            bf16_flops_per_s=UNBOUNDED_RATE,
            fp8_flops_per_s=UNBOUNDED_RATE,
            int8_flops_per_s=UNBOUNDED_RATE,
            vector_f32_ops_per_s=UNBOUNDED_RATE,
        )
    elif mode == "mxu":
        chip_spec = dataclasses.replace(
            chip_spec,
            hbm_bw_bytes_per_s=UNBOUNDED_RATE,
            vector_f32_ops_per_s=UNBOUNDED_RATE,
            ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
            ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        )
    elif mode == "vpu":
        chip_spec = dataclasses.replace(
            chip_spec,
            bf16_flops_per_s=UNBOUNDED_RATE,
            fp8_flops_per_s=UNBOUNDED_RATE,
            int8_flops_per_s=UNBOUNDED_RATE,
            hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        )
    return dataclasses.replace(
        chip_spec,
        bf16_flops_per_s=overrides.get("bf16_flops_per_s", chip_spec.bf16_flops_per_s),
        fp8_flops_per_s=overrides.get("fp8_flops_per_s", chip_spec.fp8_flops_per_s),
        int8_flops_per_s=overrides.get("int8_flops_per_s", chip_spec.int8_flops_per_s),
        hbm_bw_bytes_per_s=overrides.get(
            "hbm_bw_bytes_per_s", chip_spec.hbm_bw_bytes_per_s
        ),
        vector_f32_ops_per_s=overrides.get(
            "vector_f32_ops_per_s", chip_spec.vector_f32_ops_per_s
        ),
        ici_link_bw_bytes_per_s=overrides.get(
            "ici_link_bw_bytes_per_s", chip_spec.ici_link_bw_bytes_per_s
        ),
        ici_egress_bw_bytes_per_s=overrides.get(
            "ici_egress_bw_bytes_per_s", chip_spec.ici_egress_bw_bytes_per_s
        ),
    )


def make_hf_config(
    kind: Literal["dense", "moe"] = "moe",
    *,
    num_layers: int = 8,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 2048,
    num_experts: int = 16,
) -> dict[str, object]:
    """Build a minimal valid dense or MoE HuggingFace config mapping."""
    text_config: dict[str, object] = {
        "model_type": "qwen3_5_moe_text",
        "dtype": "bfloat16",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
    }
    if kind == "dense":
        text_config["intermediate_size"] = 4096
    else:
        text_config.update(
            {
                "intermediate_size": 0,
                "moe_intermediate_size": moe_intermediate_size,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
            }
        )
    return {"text_config": text_config}


def measure_kv_context_delta_gb(
    profile: models.ModelProfile,
    workload_low: specs.WorkloadSpec,
    context_high: int,
    chip_spec: specs.ChipSpec,
) -> float:
    """Return HBM delta in GB between `context_high` and `workload_low.context`."""
    workload_high = dataclasses.replace(workload_low, context=context_high)
    return (
        advisor.advise(profile, workload_high, chip_spec).hbm_used_gb
        - advisor.advise(profile, workload_low, chip_spec).hbm_used_gb
    )
