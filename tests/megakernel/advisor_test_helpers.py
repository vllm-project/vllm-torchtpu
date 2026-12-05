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

import contextlib
import copy
import dataclasses
import http.client
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import constants, models, serve, specs, verdict

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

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
# 2-decimal rounding of `DisaggHandoffSpec.{kv,state}_wire_mb`.
ROUND_HALF_UNIT_HANDOFF_MB = 0.005
HTTP_STATUS_OK = 200
HTTP_STATUS_BAD_REQUEST = 400


def minimal_valid_core_layout(
    layout: advisor.ParallelLayout,
    *,
    max_rank: int = DEFAULT_MAX_CORE_RANK,
) -> advisor.ParallelLayout:
    """Return a valid core-sized layout preserving EP/DP coupling and modes.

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
        execution=layout.execution,
        host_table_hbm_overrides=layout.host_table_hbm_overrides,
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
    execution: constants.ExecutionMode | None
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] | None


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
    execution = overrides.get("execution")
    host_table_hbm_overrides = overrides.get("host_table_hbm_overrides")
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
        execution=base.execution if execution is None else execution,
        host_table_hbm_overrides=(
            base.host_table_hbm_overrides
            if host_table_hbm_overrides is None
            else host_table_hbm_overrides
        ),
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


def post_json(
    host: str,
    port: int,
    path: str,
    payload: Mapping[str, object],
    *,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, object]]:
    """Send a JSON HTTP POST request and return status code and decoded JSON body."""
    body = json.dumps(dict(payload)).encode("utf-8")
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def post_json_ok(
    host: str,
    port: int,
    path: str,
    payload: Mapping[str, object],
    *,
    timeout_s: float = 30.0,
) -> dict[str, object]:
    """Send a JSON HTTP POST request, assert HTTP 200 OK, and return the body."""
    status, body = post_json(host, port, path, payload, timeout_s=timeout_s)
    assert status == HTTP_STATUS_OK, f"{path} returned {status}: {body}"
    return body


@contextlib.contextmanager
def running_workbench_server(
    model: models.ModelProfile | str,
    *,
    chip: str = "tpu7x",
    base_workload: specs.WorkloadSpec | None = None,
) -> Iterator[tuple[str, int]]:
    """Start an ephemeral workbench server on a daemon thread and stop on exit."""
    server = serve.create_workbench_server(
        model=model,
        chip=chip,
        options=serve.WorkbenchServerOptions(port=0, base_workload=base_workload),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield str(server.server_address[0]), server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def json_roundtrip(payload: object) -> object:
    """Serialize and parse `payload` through JSON to match HTTP wire types."""
    return json.loads(json.dumps(payload))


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
    num_linear_layers: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    linear_conv_kernel: int
    num_moe_layers: int
    num_attention_layers: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_experts: int
    top_k: int
    kv_lora_rank: int
    q_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    o_lora_rank: int
    o_groups: int
    ced_boundary: int
    ar_slots_per_layer: int
    weight_dtype: str
    expert_dtype: str
    act_dtype: str
    weight_block_k: int
    expert_weight_block_k: int | None
    kv_dtype: str
    state_dtype: str
    residual_streams: int
    dcp_span: constants.DcpSpan
    expert_act_dtype: str
    sparse_attn: specs.SparseAttnSpec | None
    hyper_connection: specs.HyperConnectionSpec | None
    host_tables: tuple[specs.HostTableBreakSpec, ...]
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
        num_linear_layers=overrides.get("num_linear_layers", 0),
        linear_key_heads=overrides.get("linear_key_heads", 0),
        linear_value_heads=overrides.get("linear_value_heads", 0),
        linear_key_dim=overrides.get("linear_key_dim", 128),
        linear_value_dim=overrides.get("linear_value_dim", 128),
        linear_conv_kernel=overrides.get("linear_conv_kernel", 4),
        num_moe_layers=overrides.get("num_moe_layers", -1),
        num_attention_layers=overrides.get("num_attention_layers", 0),
        moe_intermediate_size=overrides.get("moe_intermediate_size", 0),
        shared_expert_intermediate_size=overrides.get(
            "shared_expert_intermediate_size", 0
        ),
        num_experts=overrides.get("num_experts", 0),
        top_k=overrides.get("top_k", 0),
        kv_lora_rank=overrides.get("kv_lora_rank", 0),
        q_lora_rank=overrides.get("q_lora_rank", 0),
        qk_nope_head_dim=overrides.get("qk_nope_head_dim", 0),
        qk_rope_head_dim=overrides.get("qk_rope_head_dim", 0),
        o_lora_rank=overrides.get("o_lora_rank", 0),
        o_groups=overrides.get("o_groups", 1),
        ced_boundary=overrides.get("ced_boundary", 0),
        ar_slots_per_layer=overrides.get("ar_slots_per_layer", 2),
        weight_dtype=overrides.get("weight_dtype", "fp8"),
        expert_dtype=overrides.get("expert_dtype", ""),
        act_dtype=overrides.get("act_dtype", ""),
        weight_block_k=overrides.get("weight_block_k", 0),
        expert_weight_block_k=overrides.get("expert_weight_block_k"),
        kv_dtype=overrides.get("kv_dtype", "fp8"),
        state_dtype=overrides.get("state_dtype", "bf16"),
        residual_streams=overrides.get("residual_streams", 1),
        dcp_span=overrides.get("dcp_span", "kv_heads"),
        expert_act_dtype=overrides.get("expert_act_dtype", ""),
        sparse_attn=overrides.get("sparse_attn"),
        hyper_connection=overrides.get("hyper_connection"),
        host_tables=overrides.get("host_tables", ()),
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
        microbatches=overrides.get("microbatches", 0),
        spec_tokens=overrides.get("spec_tokens", 0),
        segment_layers=overrides.get("segment_layers", 0),
        layer_groups=overrides.get("layer_groups", ()),
        max_rows_per_call=overrides.get("max_rows_per_call", 0),
        kv_page_size=overrides.get(
            "kv_page_size", constants.TURBOQUANT_DEFAULT_PAGE_SIZE
        ),
        vmem_budget_mib=overrides.get("vmem_budget_mib"),
        execution=overrides.get("execution"),
        layout_execution=overrides.get("layout_execution", "full"),
        host_table_hbm_overrides=overrides.get("host_table_hbm_overrides"),
        layout_host_table_hbm_overrides=overrides.get(
            "layout_host_table_hbm_overrides", ()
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
    pcie_h2d_bw_bytes_per_s: float
    collective_latency_s: float
    collective_latency_us_bracket: tuple[float, float]


def make_chip(
    mode: Literal["default", "hbm", "mxu", "vpu", "io_only"] = "default",
    **overrides: Unpack[ChipOverrides],
) -> specs.ChipSpec:
    """Build a `tpu7x` chip isolated to HBM, MXU, VPU, or PCIe I/O bounds."""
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
    elif mode == "io_only":
        chip_spec = dataclasses.replace(
            chip_spec,
            bf16_flops_per_s=UNBOUNDED_RATE,
            fp8_flops_per_s=UNBOUNDED_RATE,
            int8_flops_per_s=UNBOUNDED_RATE,
            hbm_bw_bytes_per_s=UNBOUNDED_RATE,
            vector_f32_ops_per_s=UNBOUNDED_RATE,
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
        pcie_h2d_bw_bytes_per_s=overrides.get(
            "pcie_h2d_bw_bytes_per_s", chip_spec.pcie_h2d_bw_bytes_per_s
        ),
        collective_latency_s=overrides.get(
            "collective_latency_s", chip_spec.collective_latency_s
        ),
        collective_latency_us_bracket=overrides.get(
            "collective_latency_us_bracket", chip_spec.collective_latency_us_bracket
        ),
    )


def make_hf_config(
    kind: Literal["dense", "moe", "csa"] = "moe",
    *,
    num_layers: int = 8,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 2048,
    num_experts: int = 16,
    ced_boundary: int | None = None,
    sliding_window: int = 0,
    text_overrides: dict[str, object] | None = None,
    quant_overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a minimal valid dense, MoE, or CSA HuggingFace config mapping."""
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
    elif kind == "csa":
        half_layers = num_layers // 2
        text_config.update(
            {
                "model_type": "glm_moe_dsa",
                "intermediate_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "vocab_size": 129280,
                "kv_source_layer_ids": [0, half_layers],
                "index_source_layer_ids": [0, half_layers],
                "compress_ratios": [2] * half_layers + [1] * (num_layers - half_layers),
                "index_topk": 512,
                "index_n_heads": 8,
                "index_head_dim": 128,
            }
        )
        if ced_boundary is not None:
            text_config["ced_boundary"] = ced_boundary
        if sliding_window > 0:
            text_config["sliding_window"] = sliding_window
    else:
        text_config.update(
            {
                "intermediate_size": 0,
                "moe_intermediate_size": moe_intermediate_size,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
            }
        )
    if text_overrides is not None:
        text_config.update(text_overrides)
    payload: dict[str, object] = {"text_config": text_config}
    if quant_overrides is not None:
        payload["quantization_config"] = copy.deepcopy(quant_overrides)
    elif kind == "csa":
        payload["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    return payload


class CacheOwnerOverrides(TypedDict, total=False):
    """Optional `SparseCacheOwner` overrides accepted by `make_cache_owner`."""

    record_tokens: float
    record_elems: int
    elem_bytes: float | None
    record_overhead_bytes: float
    replication: constants.SparseCacheReplication
    users: tuple[int, ...]
    max_scan_records: int | None


def make_cache_owner(
    layer: int = 0,
    **overrides: Unpack[CacheOwnerOverrides],
) -> specs.SparseCacheOwner:
    """Build a `SparseCacheOwner` fixture with concise parameter defaults."""
    unknown_keys = set(overrides) - set(CacheOwnerOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected cache-owner overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    return specs.SparseCacheOwner(
        layer=layer,
        record_tokens=overrides.get("record_tokens", 1.0),
        record_elems=overrides.get("record_elems", 0),
        elem_bytes=overrides.get("elem_bytes"),
        record_overhead_bytes=overrides.get("record_overhead_bytes", 0.0),
        replication=overrides.get("replication", "per_rank"),
        users=overrides.get("users", ()),
        max_scan_records=overrides.get("max_scan_records"),
    )


class SparseSpecOverrides(TypedDict, total=False):
    """Optional `SparseAttnSpec` overrides accepted by `make_sparse_spec`."""

    window_tokens: int
    window_bytes_per_token: float
    window_layers: tuple[int, ...]
    select_tokens: int
    index_heads: int
    index_kv_heads: int
    index_dim: int
    index_compress_ratio: int
    kv_owners: tuple[specs.SparseCacheOwner, ...]
    index_owners: tuple[specs.SparseCacheOwner, ...]
    shared_kv_mqa: bool
    kv_owner_ring_bytes_per_req: int


def make_sparse_spec(
    kind: constants.SparseAttnKind = "csa",
    **overrides: Unpack[SparseSpecOverrides],
) -> specs.SparseAttnSpec:
    """Build a `SparseAttnSpec` fixture with optional window, indexer, and owners."""
    unknown_keys = set(overrides) - set(SparseSpecOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected sparse-spec overrides: {sorted(unknown_keys)}"
        raise TypeError(msg)
    return specs.SparseAttnSpec(
        kind=kind,
        window_tokens=overrides.get("window_tokens", 0),
        window_bytes_per_token=overrides.get("window_bytes_per_token", 0.0),
        window_layers=overrides.get("window_layers", ()),
        select_tokens=overrides.get("select_tokens", 0),
        index_heads=overrides.get("index_heads", 0),
        index_kv_heads=overrides.get("index_kv_heads", 1),
        index_dim=overrides.get("index_dim", 0),
        index_compress_ratio=overrides.get("index_compress_ratio", 1),
        kv_owners=overrides.get("kv_owners", ()),
        index_owners=overrides.get("index_owners", ()),
        shared_kv_mqa=overrides.get("shared_kv_mqa", False),
        kv_owner_ring_bytes_per_req=overrides.get("kv_owner_ring_bytes_per_req", 0),
    )


def register_synthetic_config(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    model_name: str,
    raw_config: dict[str, object],
) -> Path:
    """Write HF `config.json` and register its parsed profile for CLI lookup."""
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.json"
    config_path.write_text(json.dumps(raw_config), encoding="utf-8")
    monkeypatch.setitem(
        models.MODEL_PRESETS,
        model_name,
        models.parse_hf_config_profile(raw_config, name=model_name),
    )
    monkeypatch.setitem(models.MODEL_PRESET_DTYPE_BASIS, model_name, "config")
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
    }
    preset_entry.update(entry_overrides)
    payload = {
        "schema": 1,
        "presets": {"demo-model": preset_entry},
        "aliases": {},
    }
    (preset_dir / "models.json").write_text(json.dumps(payload), encoding="utf-8")


def build_csa_shared_owner_profile() -> tuple[
    models.ModelProfile, specs.SparseAttnSpec
]:
    """Build a synthetic 40-layer CSA profile sharing KV and index cache owners."""
    candidate_source_layer = 20
    num_layers = 40
    kv_owners_rate2 = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=2.0,
            record_elems=512,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, layer_idx + 6)),
        )
        for layer_idx in (2, 8, 14)
    )
    kv_owners_rate1 = (
        make_cache_owner(
            layer=candidate_source_layer,
            record_tokens=1.0,
            record_elems=512,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(candidate_source_layer, num_layers)),
        ),
    )
    index_owners_rate2 = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=2.0,
            record_elems=128,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, layer_idx + 6)),
        )
        for layer_idx in (2, 8, 14)
    )
    index_owners_rate1 = tuple(
        make_cache_owner(
            layer=layer_idx,
            record_tokens=1.0,
            record_elems=128,
            elem_bytes=1.0,
            record_overhead_bytes=4.0,
            replication="per_rank",
            users=tuple(range(layer_idx, min(num_layers, layer_idx + 4))),
            max_scan_records=16384 if layer_idx > candidate_source_layer else None,
        )
        for layer_idx in (20, 24, 28, 32, 36)
    )
    csa_spec = make_sparse_spec(
        kind="csa",
        window_tokens=128,
        window_bytes_per_token=1024.0,
        window_layers=tuple(range(num_layers)),
        select_tokens=512,
        index_heads=32,
        index_kv_heads=1,
        index_dim=128,
        kv_owners=(*kv_owners_rate2, *kv_owners_rate1),
        index_owners=(*index_owners_rate2, *index_owners_rate1),
        shared_kv_mqa=True,
        kv_owner_ring_bytes_per_req=12288,
    )
    csa_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="synthetic-csa",
            num_layers=num_layers,
            hidden_size=5120,
            num_attention_heads=64,
            num_kv_heads=1,
            head_dim=512,
            q_lora_rank=1280,
            o_lora_rank=1024,
            o_groups=8,
            index_topk=512,
            index_n_heads=32,
            index_head_dim=128,
            sparse_attn=csa_spec,
        )
    )
    return csa_profile, csa_spec


def build_saturation_test_profiles() -> tuple[tuple[models.ModelProfile, int], ...]:
    """Build (profile, saturation_context_cap) fixtures for SWA, QSA, and MSA."""
    csa_profile, csa_spec = build_csa_shared_owner_profile()
    swa_only_profile = models.finalize_model_profile(
        dataclasses.replace(
            csa_profile,
            sparse_attn=dataclasses.replace(
                csa_spec, select_tokens=0, kv_owners=(), index_owners=()
            ),
        )
    )
    qsa_profile = make_profile(
        "synthetic-qsa",
        num_layers=12,
        hidden_size=2560,
        num_attention_heads=24,
        num_kv_heads=2,
        head_dim=256,
        sparse_attn=make_sparse_spec(
            kind="qsa",
            window_tokens=0,
            select_tokens=2051,
            index_heads=4,
            index_kv_heads=1,
            index_dim=128,
            index_compress_ratio=4,
        ),
    )
    msa_profile = make_profile(
        "synthetic-msa",
        num_layers=12,
        hidden_size=4096,
        num_attention_heads=32,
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
        ),
    )
    return (swa_only_profile, 128), (qsa_profile, 2051), (msa_profile, 2176)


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


class HostTableOverrides(TypedDict, total=False):
    """Optional `HostTableBreakSpec` overrides accepted by `build_engram_host_table`."""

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
    unknown_keys = set(overrides) - set(HostTableOverrides.__annotations__)
    if unknown_keys:
        msg = f"Unexpected host-table overrides: {sorted(unknown_keys)}"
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
        profile,
        tpu7x,
        options=advisor.RegimeSweepOptions(tp=1, dp=8, ep=8),
    )
    ced_override_parallelism = dataclasses.replace(
        base_sweep.parallelism,
        execution="ced",
        host_table_hbm_overrides=(("engram_l1", True),),
        layer_groups=(),
    )
    ced_override_sweep = dataclasses.replace(
        base_sweep,
        parallelism=ced_override_parallelism,
        vmem_reference_scope="layer_group",
    )
    no_override_sweep = dataclasses.replace(
        base_sweep,
        parallelism=dataclasses.replace(
            ced_override_parallelism, host_table_hbm_overrides=()
        ),
        vmem_reference_scope="layer_group",
    )
    return (
        profile,
        tpu7x,
        ced_override_parallelism,
        ced_override_sweep,
        no_override_sweep,
    )


def build_tp_flip_profiles() -> tuple[models.ModelProfile, models.ModelProfile]:
    """Build host-table and 4-bit KV profiles whose HBM-min TP doubles on overrides."""
    large_table_bytes = 900_000_000_000
    tp_sharded_table = build_engram_host_table(
        shard_axis="tp", table_bytes_total=large_table_bytes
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
        host_tables=(tp_sharded_table,),
    )
    kv_layers = 38
    kv_heads = 64
    head_dim = 128
    hidden_size = 2048
    intermediate_size = 4096
    kv_profile = make_profile(
        "turboquant-kv-tp-doubling",
        num_layers=kv_layers,
        num_attention_layers=kv_layers,
        num_attention_heads=kv_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        kv_dtype="turboquant_4bit_nc",
    )
    return table_profile, kv_profile
