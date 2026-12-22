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
from typing import Literal, TypedDict, Unpack, cast

from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, specs, verdict
from vllm_torchtpu.megakernel.advisor.roofline import _compute_layer_parts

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
    layout: advisor.ParallelLayout, *, max_rank: int = DEFAULT_MAX_CORE_RANK
) -> advisor.ParallelLayout:
    """Return a valid core-sized layout preserving EP/DP coupling."""
    tp_r, ep_r = min(layout.tp, max_rank), min(layout.ep, max_rank)
    dp_r = layout.dp if tp_r % max(1, ep_r) != 0 else 1
    return advisor.ParallelLayout(tp=tp_r, ep=ep_r, dp=dp_r)


def build_preset_workload(
    model_slug: str, phase: advisor.Phase, **overrides: object
) -> advisor.WorkloadSpec:
    """Build a DP-aligned WorkloadSpec projected from a shipped deployment preset."""
    allowed = {
        "per_replica_batch",
        "use_decode_layout",
        "batch",
        "isl",
        "osl",
        "context",
        "spec_tokens",
        "chunk_size",
        "pp",
        "pcp",
        "layer_groups",
    }
    if unknown := set(overrides) - allowed:
        msg = f"Unexpected workload overrides: {sorted(unknown)}"
        raise TypeError(msg)
    prb = overrides.pop("per_replica_batch", None)
    use_dec = bool(overrides.pop("use_decode_layout", False))
    batch = overrides.pop("batch", None)
    if batch is not None and prb is not None:
        msg = "Pass at most one of batch and per_replica_batch"
        raise ValueError(msg)
    preset = advisor.DEPLOYMENT_PRESETS[model_slug]
    lay = preset.decode if use_dec or phase in ("decode", "verify") else preset.prefill
    dflt_rb = (
        DEFAULT_PREFILL_REPLICA_BATCH
        if phase == "prefill"
        else DEFAULT_DECODE_REPLICA_BATCH
    )
    rb = prb if prb is not None else dflt_rb
    res_b = specs.align_batch_to_dp(batch, lay.dp) if batch is not None else rb * lay.dp
    stok = (
        (lay.spec_tokens or preset.decode.spec_tokens or constants.DEFAULT_SPEC_TOKENS)
        if phase in ("verify", "mixed")
        else 0
    )
    base = advisor.WorkloadSpec(phase=phase, batch=res_b, spec_tokens=stok).with_layout(
        lay
    )
    return dataclasses.replace(
        base, **{k: v for k, v in overrides.items() if v is not None}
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


def eval_per_op(
    profile: models.ModelProfile | str,
    workload: specs.WorkloadSpec,
    chip: specs.ChipSpec | str,
) -> advisor.ScopeEstimate:
    """Evaluate scopes and return the `per_op` ScopeEstimate."""
    return scope_by_name(advisor.evaluate_scopes(profile, workload, chip), "per_op")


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
    payload = json.loads((HF_CONFIG_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = f"Expected dict snapshot payload for {slug!r}"
        raise TypeError(msg)
    return payload


def load_hf_snapshot_config(slug: str) -> dict[str, object]:
    """Return a deep copy of the HuggingFace config mapping for one model slug."""
    cfg = load_hf_snapshot(slug)["config"]
    if not isinstance(cfg, dict):
        msg = f"Expected dict config in snapshot {slug!r}"
        raise TypeError(msg)
    return copy.deepcopy(cfg)


def make_profile(
    name: str = "test-model", *, finalize: bool = True, **overrides: object
) -> models.ModelProfile:
    """Build a synthetic `ModelProfile` fixture with optional field overrides."""
    base = models.ModelProfile(
        name=name,
        num_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        ar_slots_per_layer=2,
        weight_dtype="fp8",
        kv_dtype="fp8",
    )
    prof = dataclasses.replace(base, **overrides)
    return models.finalize_model_profile(prof) if finalize else prof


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
    op_overhead_us: float | None


def make_workload(
    phase: advisor.Phase = "decode", **overrides: Unpack[WorkloadOverrides]
) -> advisor.WorkloadSpec:
    """Build a synthetic `WorkloadSpec` fixture with concise overrides."""
    if unknown := set(overrides) - set(WorkloadOverrides.__annotations__):
        msg = f"Unexpected workload overrides: {sorted(unknown)}"
        raise TypeError(msg)
    base = specs.WorkloadSpec(
        phase=phase,
        batch=16,
        tp=8,
        ep=1,
        isl=4096,
        osl=1024,
        context=0,
        kv_page_size=constants.TURBOQUANT_DEFAULT_PAGE_SIZE,
        dispatch_regime="auto",
        moe_mode="masked_on_chip",
    )
    return dataclasses.replace(base, **overrides)


def make_zero_floor_workload(
    phase: advisor.Phase = "decode", **overrides: Unpack[WorkloadOverrides]
) -> specs.WorkloadSpec:
    """Construct a `zero_floor` WorkloadSpec fixture with concise overrides."""
    return make_workload(phase, dispatch_regime="zero_floor", **overrides)


def make_chip(
    mode: Literal["default", "hbm", "matmul", "vector"] = "default",
    **overrides: object,
) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to HBM, matmul, or vector bounds when requested."""
    flops = ("bf16_flops_per_s", "fp8_flops_per_s", "int8_flops_per_s")
    mode_keys: dict[str, tuple[str, ...]] = {
        "hbm": (*flops, "vector_f32_ops_per_s"),
        "matmul": (
            "hbm_bw_bytes_per_s",
            "vector_f32_ops_per_s",
            "ici_link_bw_bytes_per_s",
            "ici_egress_bw_bytes_per_s",
        ),
        "vector": (*flops, "hbm_bw_bytes_per_s"),
    }
    updates = dict.fromkeys(mode_keys.get(mode, ()), UNBOUNDED_RATE)
    return dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"), **{**updates, **overrides}
    )


def make_vector_chip(**overrides: object) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to vector compute bounds."""
    return make_chip("vector", **overrides)


def make_hbm_chip(**overrides: object) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to HBM bandwidth bounds."""
    return make_chip("hbm", **overrides)


def make_hf_config(
    kind: Literal["dense", "moe"] = "moe",
    *,
    num_layers: int = 8,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 2048,
    num_experts: int = 16,
) -> dict[str, object]:
    """Build a minimal valid dense or MoE HuggingFace config mapping."""
    tc: dict[str, object] = {
        "model_type": "qwen3_5_moe_text",
        "dtype": "bfloat16",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
    }
    extra: dict[str, object] = (
        {"intermediate_size": 4096}
        if kind == "dense"
        else {
            "intermediate_size": 0,
            "moe_intermediate_size": moe_intermediate_size,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
        }
    )
    return {"text_config": {**tc, **extra}}


def measure_kv_context_delta_gb(
    profile: models.ModelProfile,
    workload_low: specs.WorkloadSpec,
    context_high: int,
    chip_spec: specs.ChipSpec,
) -> float:
    """Return HBM delta in GB between `context_high` and `workload_low.context`."""
    wh = dataclasses.replace(workload_low, context=context_high)
    return (
        advisor.advise(profile, wh, chip_spec).hbm_used_gb
        - advisor.advise(profile, workload_low, chip_spec).hbm_used_gb
    )


def compute_decoder_param_count(profile: models.ModelProfile) -> int:
    """Return unsharded decoder-only parameter count using advisor physics math."""
    la, lm = profile.num_attention_layers, max(0, profile.num_moe_layers)
    li = min(la, profile.num_indexer_layers) if models.has_dsa_profile(profile) else 0
    parts = _compute_layer_parts(profile, (1, 1, 1, 1, 1))
    total = (
        la * parts.attn_params
        + li * parts.indexer_query_proj_params
        + profile.num_linear_layers * parts.linear_attn_params
        + (profile.num_layers - lm) * parts.dense_ffn_params
        + lm * (parts.shared_expert_params + parts.latent_proj_params)
        + lm * profile.num_experts * parts.routed_expert_params
        + lm * profile.hidden_size * profile.num_experts
        + li * parts.indexer_key_weight_proj_params
        + models.hyper_connection_param_count(
            profile.hyper_connection, profile.num_layers, profile.hidden_size
        )
    )
    return round(total)


def find_regime_by_label_prefix(
    sweep: specs.AdvisorSweepReport, prefix: str = "Decode Med"
) -> specs.RegimeEntry:
    """Return first regime entry in `sweep` whose label starts with `prefix`."""
    return next(entry for entry in sweep.regimes if entry.label.startswith(prefix))


HF_SCALAR_INT_ZERO_FIELDS: tuple[str, ...] = (
    "expert_weight_block_k",
    "weight_block_k",
    "block_k",
    "text_weight_block_k",
)


def build_scalar_int_hf_config(
    field_name: str, field_value: object
) -> dict[str, object]:
    """Build an HF config mapping exercising one scalar integer parser field."""
    cfg = make_hf_config("moe")
    if field_name in ("expert_weight_block_k", "weight_block_k", "block_k"):
        cfg["quantization_config"] = {"quant_method": "fp8", field_name: field_value}
        return cfg
    tc = cast("dict[str, object]", cfg["text_config"])
    if field_name in ("text_weight_block_k", "text_expert_weight_block_k"):
        tc[field_name.removeprefix("text_")] = field_value
        return cfg
    ctx = {
        "hc_count": {"hc_lowrank": 64},
        "hc_lowrank": {"hc_count": 4},
        "hc_mult": {"hc_sinkhorn_iters": 10},
        "hc_sinkhorn_iters": {"hc_mult": 4},
    }
    tc.update(ctx[field_name])
    tc[field_name] = field_value
    return cfg


def hf_scalar_int_invalid_cases() -> list[tuple[str, object, str]]:
    """Return `(field_name, invalid_value, case_id)` rows for scalar int guards."""
    fields = (
        "expert_weight_block_k",
        "weight_block_k",
        "block_k",
        "text_weight_block_k",
        "hc_count",
        "hc_lowrank",
        "hc_mult",
        "hc_sinkhorn_iters",
    )
    rows = [
        (f, val, f"{f}-{tag}")
        for f in fields
        for tag, val in (("true", True), ("float", 1.5), ("neg1", -1))
    ]
    return [
        *rows,
        ("hc_count", 0, "hc_count-zero"),
        ("hc_lowrank", 0, "hc_lowrank-zero"),
        ("hc_mult", 0, "hc_mult-zero"),
        ("hc_sinkhorn_iters", 0, "hc_sinkhorn_iters-zero"),
        ("text_expert_weight_block_k", True, "text_expert_weight_block_k-true"),
    ]
