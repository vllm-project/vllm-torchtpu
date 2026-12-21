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
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack, cast

from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, roofline, specs, verdict
from vllm_torchtpu.megakernel.advisor.roofline import (
    _compute_layer_parts,
    _count_local_indexer_layers,
    _sparse_indexer_proj_params,
)

if TYPE_CHECKING:
    import pytest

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
# 2-decimal rounding of `DisaggHandoffSpec.kv_wire_mb`.
ROUND_HALF_UNIT_HANDOFF_MB = 0.005


def minimal_valid_core_layout(
    layout: advisor.ParallelLayout, *, max_rank: int = DEFAULT_MAX_CORE_RANK
) -> advisor.ParallelLayout:
    """Return a valid core-sized layout preserving EP/DP coupling and execution."""
    tp_r, ep_r = min(layout.tp, max_rank), min(layout.ep, max_rank)
    dp_r = layout.dp if tp_r % max(1, ep_r) != 0 else 1
    return advisor.ParallelLayout(
        tp=tp_r,
        ep=ep_r,
        dp=dp_r,
        execution=layout.execution,
        host_table_hbm_overrides=layout.host_table_hbm_overrides,
    )


def build_preset_workload(
    model_slug: str, phase: advisor.Phase, **overrides: object
) -> advisor.WorkloadSpec:
    """Build a DP-aligned WorkloadSpec projected from a shipped deployment preset.

    Maps `"mixed"` through `models.preset_layout_for` (the decode or saturation
    layout) rather than the prefill layout.
    """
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
        "execution",
        "host_table_hbm_overrides",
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
    lay = preset.decode if use_dec else models.preset_layout_for(preset, phase=phase)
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
    microbatches: int
    spec_tokens: int
    segment_layers: int
    layer_groups: tuple[int, ...]
    max_rows_per_call: int
    kv_page_size: int
    vmem_budget_mib: float | None
    execution: constants.ExecutionMode | None
    layout_execution: constants.ExecutionMode
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] | None
    layout_host_table_hbm_overrides: tuple[tuple[str, bool], ...]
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
    mode: Literal["default", "hbm", "matmul", "vector", "io_only"] = "default",
    **overrides: object,
) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to HBM, matmul, vector, or PCIe I/O bounds."""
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
        "io_only": (*flops, "hbm_bw_bytes_per_s", "vector_f32_ops_per_s"),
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
    kind: Literal["dense", "moe", "csa"] = "moe",
    **overrides: object,
) -> dict[str, object]:
    """Build a minimal valid dense, MoE, or CSA HuggingFace config mapping."""
    allowed = {
        "num_layers",
        "hidden_size",
        "moe_intermediate_size",
        "num_experts",
        "ced_boundary",
        "sliding_window",
        "text_overrides",
        "quant_overrides",
    }
    if unknown := set(overrides) - allowed:
        msg = f"Unexpected HF config overrides: {sorted(unknown)}"
        raise TypeError(msg)
    nl = int(overrides.get("num_layers", 8))
    tc: dict[str, object] = {
        "model_type": "qwen3_5_moe_text",
        "dtype": "bfloat16",
        "num_hidden_layers": nl,
        "hidden_size": overrides.get("hidden_size", 2048),
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
    }
    if kind == "dense":
        tc["intermediate_size"] = 4096
    elif kind == "csa":
        half = nl // 2
        tc.update(
            {
                "model_type": "glm_moe_dsa",
                "intermediate_size": 4096,
                "num_attention_heads": 32,
                "head_dim": 128,
                "vocab_size": 129280,
                "kv_source_layer_ids": [0, half],
                "index_source_layer_ids": [0, half],
                "compress_ratios": [2] * half + [1] * (nl - half),
                "index_topk": 512,
                "index_n_heads": 8,
                "index_head_dim": 128,
            }
        )
        if (ced_b := overrides.get("ced_boundary")) is not None:
            tc["ced_boundary"] = ced_b
        if int(overrides.get("sliding_window", 0)) > 0:
            tc["sliding_window"] = overrides["sliding_window"]
    else:
        tc.update(
            {
                "intermediate_size": 0,
                "moe_intermediate_size": overrides.get("moe_intermediate_size", 2048),
                "num_experts": overrides.get("num_experts", 16),
                "num_experts_per_tok": 2,
            }
        )
    if (text_ov := overrides.get("text_overrides")) is not None:
        tc.update(text_ov)
    payload: dict[str, object] = {"text_config": tc}
    if (q_ov := overrides.get("quant_overrides")) is not None:
        payload["quantization_config"] = copy.deepcopy(q_ov)
    elif kind == "csa":
        payload["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    return payload


def make_cache_owner(layer: int = 0, **overrides: object) -> specs.SparseCacheOwner:
    """Build a `SparseCacheOwner` fixture with optional field overrides."""
    return specs.SparseCacheOwner(layer=layer, **overrides)


def make_sparse_spec(
    kind: constants.SparseAttnKind = "csa", **overrides: object
) -> specs.SparseAttnSpec:
    """Build a `SparseAttnSpec` fixture with optional field overrides."""
    return specs.SparseAttnSpec(kind=kind, **overrides)


def make_qsa_profile(
    name: str = "synthetic-qsa", **overrides: object
) -> models.ModelProfile:
    """Build a canonical finalized QSA sparse-attention profile."""
    defaults: dict[str, object] = {
        "num_layers": 12,
        "hidden_size": 2560,
        "num_attention_heads": 24,
        "num_kv_heads": 2,
        "head_dim": 256,
        "sparse_attn": make_sparse_spec(
            "qsa",
            window_tokens=0,
            select_tokens=2051,
            index_heads=4,
            index_kv_heads=1,
            index_dim=128,
            index_compress_ratio=4,
        ),
    }
    return make_profile(name, **{**defaults, **overrides})


def make_csa_profile(
    name: str = "synthetic-csa", **overrides: object
) -> models.ModelProfile:
    """Build a canonical finalized 40-layer CSA shared-owner profile."""
    num_layers, cand_src = int(overrides.get("num_layers", 40)), 20
    kv_owners = (
        *(
            make_cache_owner(
                lyr,
                record_tokens=2.0,
                record_elems=512,
                elem_bytes=1.0,
                record_overhead_bytes=4.0,
                users=tuple(range(lyr, lyr + 6)),
            )
            for lyr in (2, 8, 14)
        ),
        make_cache_owner(
            cand_src,
            record_tokens=1.0,
            record_elems=512,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            users=tuple(range(cand_src, num_layers)),
        ),
    )
    idx_owners = (
        *(
            make_cache_owner(
                lyr,
                record_tokens=2.0,
                record_elems=128,
                elem_bytes=1.0,
                record_overhead_bytes=4.0,
                users=tuple(range(lyr, lyr + 6)),
            )
            for lyr in (2, 8, 14)
        ),
        *(
            make_cache_owner(
                lyr,
                record_tokens=1.0,
                record_elems=128,
                elem_bytes=1.0,
                record_overhead_bytes=4.0,
                users=tuple(range(lyr, min(num_layers, lyr + 4))),
                max_scan_records=16384 if lyr > cand_src else None,
            )
            for lyr in (20, 24, 28, 32, 36)
        ),
    )
    default_sp = make_sparse_spec(
        "csa",
        window_tokens=128,
        window_bytes_per_token=1024.0,
        window_layers=tuple(range(num_layers)),
        select_tokens=512,
        index_heads=32,
        index_kv_heads=1,
        index_dim=128,
        kv_owners=kv_owners,
        index_owners=idx_owners,
        shared_kv_mqa=True,
        kv_owner_ring_bytes_per_req=12288,
    )
    defaults: dict[str, object] = {
        "num_layers": num_layers,
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "num_kv_heads": 1,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "sparse_attn": default_sp,
    }
    return make_profile(name, **{**defaults, **overrides})


def make_msa_profile(
    name: str = "synthetic-msa", **overrides: object
) -> models.ModelProfile:
    """Build a canonical finalized MSA sparse-attention profile."""
    defaults: dict[str, object] = {
        "num_layers": 12,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_kv_heads": 4,
        "head_dim": 128,
        "dcp_span": "tp_group",
        "sparse_attn": make_sparse_spec(
            "msa",
            window_tokens=128,
            select_tokens=2048,
            index_heads=4,
            index_kv_heads=1,
            index_dim=128,
        ),
    }
    return make_profile(name, **{**defaults, **overrides})


def make_ced_profile(
    name: str = "synthetic-ced",
    *,
    num_layers: int = 8,
    ced_boundary: int = 4,
    **overrides: object,
) -> models.ModelProfile:
    """Build a canonical finalized CSA+CED profile with encoder/decoder splits."""
    kv_owners = (
        make_cache_owner(
            0,
            record_tokens=1.0,
            record_elems=512,
            elem_bytes=1.0,
            users=tuple(range(ced_boundary)),
        ),
    )
    defaults: dict[str, object] = {
        "num_layers": num_layers,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "intermediate_size": 4096,
        "ced_boundary": ced_boundary,
        "sparse_attn": make_sparse_spec(
            "csa",
            window_tokens=128,
            window_bytes_per_token=512.0,
            window_layers=tuple(range(num_layers)),
            select_tokens=512,
            kv_owners=kv_owners,
            shared_kv_mqa=True,
        ),
    }
    return make_profile(name, **{**defaults, **overrides})


def register_synthetic_config(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    model_name: str,
    raw_config: dict[str, object],
) -> Path:
    """Write HF `config.json` and register its parsed profile via `monkeypatch`."""
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.json"
    config_path.write_text(json.dumps(raw_config), encoding="utf-8")
    parsed = models.parse_hf_config_profile(raw_config, name=model_name)
    monkeypatch.setattr(
        models,
        "MODEL_PRESETS",
        MappingProxyType({**models.MODEL_PRESETS, model_name: parsed}),
    )
    monkeypatch.setattr(
        models,
        "MODEL_PRESET_DTYPE_BASIS",
        MappingProxyType({**models.MODEL_PRESET_DTYPE_BASIS, model_name: "config"}),
    )
    return config_path


def write_single_preset_json(
    preset_dir: Path, entry_overrides: dict[str, object]
) -> None:
    """Write a minimal `models.json` fixture with one preset entry."""
    preset_entry: dict[str, object] = {
        "num_layers": 4,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 32,
        "dtype_basis": "config",
        **entry_overrides,
    }
    payload = {"schema": 1, "presets": {"demo-model": preset_entry}, "aliases": {}}
    (preset_dir / "models.json").write_text(json.dumps(payload), encoding="utf-8")


def build_csa_shared_owner_profile() -> tuple[
    models.ModelProfile, specs.SparseAttnSpec
]:
    """Return canonical CSA shared-owner `(profile, sparse_attn)` fixture."""
    prof = make_csa_profile()
    assert prof.sparse_attn is not None
    return prof, prof.sparse_attn


def build_saturation_test_profiles() -> tuple[tuple[models.ModelProfile, int], ...]:
    """Build `(profile, saturation_context_cap)` fixtures for SWA, QSA, and MSA."""
    csa_prof, csa_spec = build_csa_shared_owner_profile()
    swa_only = models.finalize_model_profile(
        dataclasses.replace(
            csa_prof,
            sparse_attn=dataclasses.replace(
                csa_spec, select_tokens=0, kv_owners=(), index_owners=()
            ),
        )
    )
    return (swa_only, 128), (make_qsa_profile(), 2051), (make_msa_profile(), 2176)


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
    stage = roofline.build_stage_plan(
        profile, specs.WorkloadSpec(phase="decode", batch=1)
    ).slowest_stage
    sparse = profile.sparse_attn
    parts = _compute_layer_parts(profile, (1, 1, 1, 1, 1))
    if sparse is not None:
        li = _count_local_indexer_layers(sparse, profile, la, stage)
        idx_q, idx_k_tot, _ = _sparse_indexer_proj_params(
            sparse, profile, 1, li, len(sparse.index_owners)
        )
    else:
        li = stage.indexer_layers
        idx_q = parts.indexer_query_proj_params
        idx_k_tot = li * parts.indexer_key_weight_proj_params
    total = (
        la * parts.attn_params
        + li * idx_q
        + profile.num_linear_layers * parts.linear_attn_params
        + (profile.num_layers - lm) * parts.dense_ffn_params
        + lm * (parts.shared_expert_params + parts.latent_proj_params)
        + lm * profile.num_experts * parts.routed_expert_params
        + lm * profile.hidden_size * profile.num_experts
        + idx_k_tot
        + models.hyper_connection_param_count(
            profile.hyper_connection, profile.num_layers, profile.hidden_size
        )
        + sum(host_table.dense_proj_params for host_table in profile.host_tables)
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


class HostTableOverrides(TypedDict, total=False):
    """Optional `HostTableBreakSpec` overrides for `build_engram_host_table`."""

    h2d_bytes_per_token: float
    hbm_resident: bool
    state_bytes_per_request: int
    dense_proj_params: int
    replicated_projection: bool


def build_engram_host_table(
    *,
    name: str = "engram_l1",
    layers: tuple[int, ...] = (1,),
    table_bytes_total: int = 101_377_628_352,
    shard_axis: constants.HostTableShardAxis = "dp_local",
    **overrides: Unpack[HostTableOverrides],
) -> specs.HostTableBreakSpec:
    """Build an offloaded or HBM-resident HostTableBreakSpec fixture."""
    if unknown := set(overrides) - set(HostTableOverrides.__annotations__):
        msg = f"Unexpected host-table overrides: {sorted(unknown)}"
        raise TypeError(msg)
    return specs.HostTableBreakSpec(
        name=name,
        layers=layers,
        table_bytes_total=table_bytes_total,
        h2d_bytes_per_token=overrides.get("h2d_bytes_per_token", 6336.0),
        hbm_resident=overrides.get("hbm_resident", False),
        shard_axis=shard_axis,
        state_bytes_per_request=overrides.get("state_bytes_per_request", 0),
        dense_proj_params=overrides.get("dense_proj_params", 0),
        replicated_projection=overrides.get("replicated_projection", False),
    )


def build_host_table_profile(
    name: str,
    *,
    num_layers: int = 40,
    ced_boundary: int = 0,
    sparse_attn: specs.SparseAttnSpec | None = None,
    host_tables: tuple[specs.HostTableBreakSpec, ...] = (),
) -> models.ModelProfile:
    """Build a finalized profile with shared geometry and optional host tables."""
    return make_profile(
        name,
        num_layers=num_layers,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        ced_boundary=ced_boundary,
        sparse_attn=sparse_attn,
        host_tables=host_tables,
    )


def build_override_sweep_pair(
    name: str,
) -> tuple[
    models.ModelProfile,
    advisor.ChipSpec,
    advisor.ParallelismRecommendation,
    advisor.AdvisorSweepReport,
    advisor.AdvisorSweepReport,
]:
    """Build a host-table profile plus with-override and without-override sweeps."""
    engram_l1 = build_engram_host_table()
    profile = build_host_table_profile(
        name,
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1024.0,
            select_tokens=512,
        ),
        host_tables=(engram_l1,),
    )
    tpu7x = advisor.resolve_chip_spec("tpu7x")
    base_sweep = advisor.advise_regimes(
        profile, tpu7x, options=advisor.RegimeSweepOptions(tp=1, dp=8, ep=8)
    )
    ced_par = dataclasses.replace(
        base_sweep.parallelism,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
        layer_groups=(),
    )
    return (
        profile,
        tpu7x,
        ced_par,
        dataclasses.replace(
            base_sweep, parallelism=ced_par, vmem_reference_scope="layer_group"
        ),
        dataclasses.replace(
            base_sweep,
            parallelism=dataclasses.replace(ced_par, host_table_hbm_overrides=()),
            vmem_reference_scope="layer_group",
        ),
    )


def build_tp_flip_profiles() -> tuple[models.ModelProfile, models.ModelProfile]:
    """Build host-table and 4-bit KV profiles whose HBM-min TP doubles on overrides."""
    tp_table = build_engram_host_table(
        shard_axis="tp", table_bytes_total=900_000_000_000
    )
    table_profile = build_host_table_profile(
        "table-hbm-tp-doubling",
        ced_boundary=20,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=128,
            window_bytes_per_token=1.0,
            select_tokens=512,
        ),
        host_tables=(tp_table,),
    )
    kv_profile = make_profile(
        "turboquant-kv-tp-doubling",
        num_layers=38,
        num_attention_layers=38,
        num_attention_heads=64,
        num_kv_heads=64,
        head_dim=128,
        hidden_size=2048,
        intermediate_size=4096,
        kv_dtype="turboquant_4bit_nc",
    )
    return table_profile, kv_profile
