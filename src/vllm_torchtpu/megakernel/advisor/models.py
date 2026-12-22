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
"""Model profile registry, HuggingFace config validation, and TPU cache policy.

HuggingFace `config.json` files own model geometry and weight quantization
(`num_layers`, `hidden_size`, `weight_dtype`, `expert_dtype`, `weight_block_k`).
TPU serving cache dtypes (`kv_dtype="fp8"`, GDN recurrent `state_dtype="bf16"`,
KDA `state_dtype="fp32"`) belong to the serving cache policy matching
`megakernel/core` unless overridden explicitly.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from math import ceil, gcd
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple, NoReturn, TypedDict, Unpack, get_args

from vllm_torchtpu.megakernel.core import errors

from .constants import (
    ATTN_TILE_TOKENS,
    BF16_BYTES,
    BITS_FP8,
    CANONICAL_WEIGHT_BLOCK_K,
    CED_HALF_DEPTH_MODEL_TYPES,
    DTYPE_BYTES,
    ENGRAM_SCALE_BLOCK_SIZE,
    FP4_WEIGHT_DTYPES,
    FP8_DTYPES,
    FP32_BYTES,
    FP32_RECURRENT_STATE_MODEL_TYPES,
    INDEXER_SCALE_BLOCK_SIZE,
    INT32_BYTES,
    INT_QUANT_DTYPES,
    KDA_MODEL_TYPES,
    KV_ONLY_DTYPES,
    MHC_DYNAMIC_PROJ_TERMS,
    MIN_HEAD_DIM,
    MIN_INTERVAL,
    MULTIMODAL_KEYS,
    MXFP4_BLOCK_K,
    MXFP8_BLOCK_K,
    NVFP4_BLOCK_K,
    PRESETS_DIR,
    STRUCTURAL_LAYER_TAGS,
    SUBLAYER_BOUNDARIES_PER_LAYER,
    SUPPORTED_ONCHIP_FAMILIES,
    VALID_ACT_DTYPES,
    VALID_LAYER_TOKENS,
    WORD_ALIGN_BYTES,
    DcpSpan,
    ExecutionMode,
    HyperConnectionKind,
    SparseAttnKind,
    SparseCacheReplication,
    canonical_kv_dtype,
)
from .specs import (
    HostTableBreakSpec,
    HyperConnectionSpec,
    Phase,
    SparseAttnSpec,
    SparseCacheOwner,
    as_mapping,
    as_scalar_number,
    as_sequence,
    checked_int,
    dataclass_from_mapping,
    format_parallel_layout_label,
    int_tuple,
    load_strict_json,
    parse_host_table_hbm_overrides,
    reject_unknown_keys,
    scalar_bool,
    scalar_str,
    validate_table_overrides_tuple,
)


class UnsupportedArchitectureError(errors.MegakernelConfigError, ValueError):
    """Raised when a model preset or HuggingFace config is unsupported or malformed."""


@dataclass(frozen=True, slots=True)
class HcPolicySpec:
    """Behavioral descriptor for a hyper-connection family variant."""

    kind: HyperConnectionKind
    supports_final_mixer: bool
    has_sinkhorn_mixing: bool


@dataclass(frozen=True, slots=True)
class SparseAttnPolicy:
    """Behavioral policy table entry for QSA, CSA, and MSA sparse attention."""

    kind: SparseAttnKind
    allows_ced: bool
    allows_dcp: bool
    replicates_index_heads: bool
    default_dcp_span: DcpSpan
    index_kv_vmem_elem_bytes: int
    requires_explicit_kv_source: bool
    synthesize_owners: bool
    homogeneous_kv_record_tokens: float
    homogeneous_index_fp32_bytes: bool


@dataclass(frozen=True, slots=True)
class _QuantMethodSpec:
    """Declarative quant_method defaults and optional block/MoE validation rules."""

    weight_dtype: str
    default_block_k: int = 0
    allowed_formats: tuple[str | None, ...] = (None,)
    required_block_size: tuple[float, ...] | None = None
    moe_algo: str = ""
    moe_format: str = ""
    moe_expert_dtype: str = ""
    moe_group_size: int = 0


@dataclass(frozen=True, slots=True)
class _ModelFamilyTraits:
    """Architecture traits mapping HuggingFace `model_type` to linear/state policy."""

    linear_family: str = "gdn"
    default_state_dtype: str = "bf16"


ONBOARDING_DOC_REF = "src/vllm_torchtpu/megakernel/advisor/README.md (Adding a Model)"
HF_TORCH_DTYPES: Mapping[str, str] = MappingProxyType(
    {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "fp32": "fp32",
        "float32": "fp32",
        "float": "fp32",
    }
)
HC_POLICIES: Mapping[str, HcPolicySpec] = MappingProxyType(
    {
        "lowrank": HcPolicySpec(
            kind="lowrank", supports_final_mixer=True, has_sinkhorn_mixing=False
        ),
        "mhc": HcPolicySpec(
            kind="mhc", supports_final_mixer=False, has_sinkhorn_mixing=True
        ),
    }
)
SPARSE_ATTN_POLICIES: Mapping[str, SparseAttnPolicy] = MappingProxyType(
    {
        "qsa": SparseAttnPolicy(
            kind="qsa",
            allows_ced=False,
            allows_dcp=True,
            replicates_index_heads=True,
            default_dcp_span="kv_heads",
            index_kv_vmem_elem_bytes=FP32_BYTES,
            requires_explicit_kv_source=False,
            synthesize_owners=True,
            homogeneous_kv_record_tokens=1.0,
            homogeneous_index_fp32_bytes=True,
        ),
        "csa": SparseAttnPolicy(
            kind="csa",
            allows_ced=True,
            allows_dcp=False,
            replicates_index_heads=False,
            default_dcp_span="kv_heads",
            index_kv_vmem_elem_bytes=BF16_BYTES,
            requires_explicit_kv_source=True,
            synthesize_owners=False,
            homogeneous_kv_record_tokens=1.0,
            homogeneous_index_fp32_bytes=False,
        ),
        "msa": SparseAttnPolicy(
            kind="msa",
            allows_ced=False,
            allows_dcp=True,
            replicates_index_heads=False,
            default_dcp_span="tp_group",
            index_kv_vmem_elem_bytes=BF16_BYTES,
            requires_explicit_kv_source=False,
            synthesize_owners=True,
            homogeneous_kv_record_tokens=float(ATTN_TILE_TOKENS),
            homogeneous_index_fp32_bytes=False,
        ),
    }
)


ATTENTION_MODULE_PREFIXES: tuple[str, ...] = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
)
ATTENTION_PROJECTION_NAMES: tuple[str, ...] = ("q_proj", "q_a_proj")
VALID_INDEXER_SCHEDULE_TOKENS: frozenset[str] = frozenset({"full", "shared", "none"})
DISABLED_OUTPUT_GATE_TYPES: frozenset[str] = frozenset({"", "none", "null", "false"})
ENABLED_OUTPUT_GATE_TYPES: frozenset[str] = frozenset(
    {"sigmoid", "swish", "silu", "gelu", "relu", "tanh", "gate", "gated", "true"}
)
SUB_BYTE_QUANT_GROUP_METHOD = "compressed-tensors"
QUANT_METHOD_SPECS: Mapping[str, _QuantMethodSpec] = MappingProxyType(
    {
        "fp8": _QuantMethodSpec(weight_dtype="fp8", default_block_k=0),
        "mxfp8": _QuantMethodSpec(
            weight_dtype="fp8",
            default_block_k=MXFP8_BLOCK_K,
            required_block_size=(1.0, float(MXFP8_BLOCK_K)),
            moe_algo="nvfp4",
            moe_format="nvfp4-pack-quantized",
            moe_expert_dtype="nvfp4",
            moe_group_size=NVFP4_BLOCK_K,
        ),
        SUB_BYTE_QUANT_GROUP_METHOD: _QuantMethodSpec(
            weight_dtype="mxfp4",
            default_block_k=MXFP4_BLOCK_K,
            allowed_formats=("mxfp4-pack-quantized",),
        ),
    }
)
MODEL_FAMILY_TRAITS: Mapping[str, _ModelFamilyTraits] = MappingProxyType(
    {
        model_type: _ModelFamilyTraits(
            linear_family="kda" if model_type in KDA_MODEL_TYPES else "gdn",
            default_state_dtype="fp32",
        )
        for model_type in sorted(FP32_RECURRENT_STATE_MODEL_TYPES)
    }
)
SUPPORTED_QUANT_SCHEMES: frozenset[tuple[str, str | None]] = frozenset(
    (method, fmt)
    for method, spec in QUANT_METHOD_SPECS.items()
    for fmt in spec.allowed_formats
)
PRESET_HYPER_CONNECTION_KEYS: frozenset[str] = frozenset(
    {"kind", "num_streams", "lowrank_dim", "sinkhorn_iters", "has_final_mixer"}
)
PRESET_HOST_TABLE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "layers",
        "table_bytes_total",
        "h2d_bytes_per_token",
        "hbm_resident",
        "shard_axis",
        "state_bytes_per_request",
        "dense_proj_params",
        "replicated_projection",
        "lookup_elem_bytes",
    }
)
HF_SPARSE_ATTENTION_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "sparse_attention_freq",
        "sparse_block_size",
        "sparse_disable_index_value",
        "sparse_index_dim",
        "sparse_init_block",
        "sparse_local_block",
        "sparse_num_index_heads",
        "sparse_score_type",
        "sparse_topk_blocks",
        "use_sparse_attention",
    }
)
# Default sparse indexer head dim matching HF QSA/CSA/MSA fallbacks.
DEFAULT_SPARSE_INDEXER_DIM = 128
# Default QSA indexer compression stride and head count when omitted in HF config.
QSA_DEFAULT_INDEX_COMPRESS_RATIO = 4
QSA_DEFAULT_INDEX_HEADS = 4
# Default MSA block span (128 tokens), top-k blocks (16), and scoring heads (4).
MSA_DEFAULT_BLOCK_SIZE = 128
MSA_DEFAULT_TOPK_BLOCKS = 16
MSA_DEFAULT_INDEX_HEADS = 4
QUANT_SUB_8BIT_WEIGHT_DTYPES: frozenset[str] = FP8_DTYPES | FP4_WEIGHT_DTYPES
DTYPE_BASIS_PHRASES: Mapping[str, str] = MappingProxyType(
    {"config": "dtypes from the cited config"}
)
PRESET_DTYPE_BASES: frozenset[str] = frozenset(DTYPE_BASIS_PHRASES)
VALID_EXECUTION_MODES: frozenset[str] = frozenset(get_args(ExecutionMode))


class DtypeOverrides(TypedDict, total=False):
    """Optional keyword dtype overrides shared across model-resolution entrypoints."""

    weight_dtype: str | None
    expert_dtype: str | None
    kv_dtype: str | None
    state_dtype: str | None
    act_dtype: str | None
    expert_act_dtype: str | None


@dataclass(frozen=True, slots=True)
class _QuantFields:
    """Normalized quantization metadata parsed from an HF config mapping."""

    torch_dtype: str
    quant_method: str
    raw_weight_dtype: str
    raw_expert_dtype: str
    raw_activation_dtype: str
    weight_block_k: int
    has_quant_config: bool
    has_explicit_torch_dtype: bool
    dense_unquantized: bool
    activation_scheme: str
    expert_weight_block_k: int | None = None
    quant_map: Mapping[str, object] = MappingProxyType({})


@dataclass(frozen=True)
class ModelProfile:
    """Architecture geometry and dtype profile for megakernel scope evaluation."""

    name: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int = 0
    num_linear_layers: int = 0
    linear_key_heads: int = 0
    linear_value_heads: int = 0
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    num_moe_layers: int = -1
    num_attention_layers: int = 0
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    index_topk: int = 0
    index_head_dim: int = 0
    index_n_heads: int = 0
    num_indexer_layers: int = 0
    linear_key_dim: int = 128
    linear_value_dim: int = 128
    linear_conv_kernel: int = 4
    routed_expert_hidden_size: int = 0
    is_periodic: bool = True
    ar_slots_per_layer: int = 2
    weight_dtype: str = "fp8"
    expert_dtype: str = ""
    act_dtype: str = ""
    weight_block_k: int = 0
    kv_dtype: str = "fp8"
    state_dtype: str = "bf16"
    model_type: str = ""
    layer_families: tuple[str, ...] = ()
    has_attn_output_gate: bool = False
    kv_compress_factor: float = 1.0
    residual_streams: int = 1
    dtype_source: str = ""
    o_lora_rank: int = 0
    o_groups: int = 1
    ced_boundary: int = 0
    dcp_span: DcpSpan = "kv_heads"
    expert_act_dtype: str = ""
    sparse_attn: SparseAttnSpec | None = None
    hyper_connection: HyperConnectionSpec | None = None
    expert_weight_block_k: int | None = None
    host_tables: tuple[HostTableBreakSpec, ...] = ()


def hyper_connection_param_count(
    hyper_connection: HyperConnectionSpec | None,
    num_layers: int,
    hidden_size: int,
    *,
    final_mixer_scale: float = 1.0,
) -> int:
    """Return hyper-connection parameter count for `num_layers` at `hidden_size`."""
    if hyper_connection is None or hyper_connection.num_streams <= 1:
        return 0
    streams = hyper_connection.num_streams
    policy = HC_POLICIES[hyper_connection.kind]
    if not policy.has_sinkhorn_mixing:
        rank = hyper_connection.lowrank_dim
        per_sublayer = (
            2 * streams * hidden_size * rank + streams * streams * hidden_size
        )
        total = num_layers * SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer
        if policy.supports_final_mixer and hyper_connection.has_final_mixer:
            total += round(2 * streams * hidden_size * rank * final_mixer_scale)
        return total
    per_sublayer = (streams * streams + MHC_DYNAMIC_PROJ_TERMS * streams) * (
        streams * hidden_size
    )
    return num_layers * SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer


def _arch_err(msg: str) -> NoReturn:
    """Raise `UnsupportedArchitectureError` with message `msg`."""
    raise UnsupportedArchitectureError(msg)


def _cfg_err(msg: str) -> NoReturn:
    """Raise `MegakernelConfigError` with message `msg`."""
    raise errors.MegakernelConfigError(msg)


def _first_str(
    mappings: tuple[Mapping[str, object], ...],
    keys: tuple[str, ...],
    default: str = "",
) -> str:
    """Return the first present string value matching `keys` across `mappings`."""
    for mapping in mappings:
        for key in keys:
            val = mapping.get(key)
            if val is None:
                continue
            if type(val) is not str or not val.strip():
                _arch_err(f"Expected non-empty string for {key!r}, got {val!r}")
            return val.strip()
    return default


def has_dsa_profile(profile: ModelProfile) -> bool:
    """Return whether `profile` carries legacy DSA sparse attention geometry."""
    if profile.sparse_attn is not None:
        return False
    return (
        profile.index_topk > 0
        and profile.index_n_heads > 0
        and profile.index_head_dim > 0
    )


def indexer_record_bytes(index_head_dim: int) -> int:
    """Return packed 4-byte-aligned FP8 key plus block-scale indexer record bytes."""
    if index_head_dim <= 0:
        return 0
    raw_bytes = index_head_dim + ceil(index_head_dim / INDEXER_SCALE_BLOCK_SIZE)
    return ((raw_bytes + WORD_ALIGN_BYTES - 1) // WORD_ALIGN_BYTES) * WORD_ALIGN_BYTES


def _attention_layer_family(profile: ModelProfile) -> str:
    """Return canonical attention family tag from `profile` geometry."""
    if profile.sparse_attn is not None:
        return profile.sparse_attn.kind
    if has_dsa_profile(profile):
        return "dsa"
    return "mla" if profile.kv_lora_rank > 0 else "gqa"


def _hyper_connection_family(profile: ModelProfile) -> str | None:
    """Return hyper-connection family tag when residual streams exceed 1."""
    if profile.hyper_connection is not None:
        if profile.hyper_connection.num_streams <= 1:
            return None
        return "mhc" if profile.hyper_connection.kind == "mhc" else "hyper_connection"
    return "hyper_connection" if profile.residual_streams > 1 else None


def _derive_layer_families(
    profile: ModelProfile, *, attn_layers: int, moe_layers: int
) -> tuple[str, ...]:
    """Derive canonical layer families from resolved model layer counts."""
    families: list[str] = []
    if attn_layers > 0:
        families.append(_attention_layer_family(profile))
    if profile.num_linear_layers > 0:
        normalized_model_type = profile.model_type.strip().lower()
        trait = MODEL_FAMILY_TRAITS.get(normalized_model_type)
        families.append(trait.linear_family if trait is not None else "gdn")
    if moe_layers > 0:
        families.append("moe")
    if moe_layers < profile.num_layers and profile.intermediate_size > 0:
        families.append("dense_mlp")
    if (hc_family := _hyper_connection_family(profile)) is not None:
        families.append(hc_family)
    if 0 < moe_layers < profile.num_layers:
        families.append("dense_prefix_moe")
    has_host_break = any(
        not host_table.hbm_resident
        and any(0 < layer_idx < profile.num_layers for layer_idx in host_table.layers)
        for host_table in profile.host_tables
    )
    if has_host_break or 0 < profile.ced_boundary < profile.num_layers:
        families.append("fusion_break")
    return tuple(families)


def _require_known_dtype(raw_val: str, field_name: str) -> str:
    """Normalize `raw_val` and validate it against `DTYPE_BYTES`."""
    normalized = raw_val.strip().lower()
    if normalized not in DTYPE_BYTES:
        _cfg_err(
            f"Unsupported {field_name}={raw_val!r}; expected {sorted(DTYPE_BYTES)}"
        )
    return normalized


def effective_expert_weight_block_k(profile: ModelProfile) -> int:
    """Return explicit expert block size or inherit `profile.weight_block_k`."""
    return (
        profile.weight_block_k
        if profile.expert_weight_block_k is None
        else profile.expert_weight_block_k
    )


def _validate_dtype_fields(profile: ModelProfile) -> None:
    """Validate dtype names and activation support on `profile`."""
    for field_name in (
        "weight_dtype",
        "expert_dtype",
        "act_dtype",
        "expert_act_dtype",
        "kv_dtype",
        "state_dtype",
    ):
        if dtype_val := getattr(profile, field_name):
            normalized = _require_known_dtype(dtype_val, field_name)
            if field_name != "kv_dtype" and normalized in KV_ONLY_DTYPES:
                _cfg_err(
                    f"Unsupported {field_name}={dtype_val!r}: KV-only dtype is "
                    "only valid for kv_dtype"
                )
    for act_field_name, act_val in (
        ("act_dtype", profile.act_dtype),
        ("expert_act_dtype", profile.expert_act_dtype),
    ):
        if act_val and act_val.strip().lower() not in VALID_ACT_DTYPES:
            _cfg_err(
                f"Unsupported {act_field_name}={act_val!r}; "
                f"expected {sorted(VALID_ACT_DTYPES)}"
            )


def _validate_layer_index_list(
    indices: Sequence[int], field_name: str, num_layers: int
) -> None:
    """Validate that `indices` holds unique layer IDs in `[0, num_layers)`."""
    seen: set[int] = set()
    for idx in indices:
        if not (0 <= idx < num_layers):
            _cfg_err(f"{field_name} index {idx} out of range [0, {num_layers})")
        if idx in seen:
            _cfg_err(f"{field_name} contains duplicate layer index {idx}")
        seen.add(idx)


def _validate_owner_list_layers(
    owners: Sequence[SparseCacheOwner], field_name: str, num_layers: int
) -> None:
    """Validate owner layers and user lists lie uniquely in `[0, num_layers)`."""
    seen: set[int] = set()
    for i, o in enumerate(owners):
        if not (0 <= o.layer < num_layers):
            _cfg_err(f"{field_name}[{i}].layer ({o.layer}) out of [0, {num_layers})")
        if o.layer in seen:
            _cfg_err(f"{field_name} contains duplicate owner layer {o.layer}")
        seen.add(o.layer)
        _validate_layer_index_list(o.users, f"{field_name}[{i}].users", num_layers)


def _validate_profile_layer_refs(profile: ModelProfile) -> None:
    """Validate sparse-attention and host-table layer IDs against `num_layers`."""
    if (sa := profile.sparse_attn) is not None:
        pfx, n = f"Model {profile.name!r} sparse_attn", profile.num_layers
        _validate_layer_index_list(sa.window_layers, f"{pfx}.window_layers", n)
        _validate_owner_list_layers(sa.kv_owners, f"{pfx}.kv_owners", n)
        _validate_owner_list_layers(sa.index_owners, f"{pfx}.index_owners", n)
    seen: set[str] = set()
    for i, tbl in enumerate(profile.host_tables):
        if tbl.name in seen:
            _cfg_err(f"Model {profile.name!r} duplicate host_tables name {tbl.name!r}")
        seen.add(tbl.name)
        _validate_layer_index_list(
            tbl.layers,
            f"Model {profile.name!r} host_tables[{i}].layers",
            profile.num_layers,
        )


def _validate_profile_scalars(profile: ModelProfile) -> None:
    """Validate direct scalar bounds and enum invariants on `profile`."""
    n, spans, exp_bk, sp = (
        profile.num_layers,
        get_args(DcpSpan),
        profile.expert_weight_block_k,
        profile.sparse_attn,
    )
    bad_ced = (
        sp is not None
        and not SPARSE_ATTN_POLICIES[sp.kind].allows_ced
        and profile.ced_boundary > 0
    )
    checks = (
        (
            not (0 <= profile.num_linear_layers <= n),
            f"num_linear_layers={profile.num_linear_layers} out of [0,{n}]",
        ),
        (
            n > 0 and not (0 <= profile.ced_boundary < n),
            f"ced_boundary={profile.ced_boundary} out of [0,{n})",
        ),
        (
            profile.dcp_span not in spans,
            f"dcp_span must be in {sorted(spans)}, got {profile.dcp_span!r}",
        ),
        (profile.o_groups < 1, f"o_groups must be >= 1, got {profile.o_groups}"),
        (
            profile.o_lora_rank < 0,
            f"o_lora_rank must be >= 0, got {profile.o_lora_rank}",
        ),
        (
            profile.q_lora_rank > 0
            and profile.kv_lora_rank == 0
            and profile.o_lora_rank == 0,
            f"q_lora_rank ({profile.q_lora_rank}) requires kv_lora_rank > 0 or "
            "o_lora_rank > 0",
        ),
        (
            profile.o_lora_rank > 0 and profile.kv_lora_rank > 0,
            f"o_lora_rank ({profile.o_lora_rank}) unsupported with "
            f"kv_lora_rank ({profile.kv_lora_rank})",
        ),
        (
            type(profile.weight_block_k) is not int or profile.weight_block_k < 0,
            f"weight_block_k invalid: {profile.weight_block_k!r}",
        ),
        (
            exp_bk is not None and (type(exp_bk) is not int or exp_bk < 0),
            f"expert_weight_block_k invalid: {exp_bk!r}",
        ),
        (
            bad_ced,
            f"ced_boundary > 0 unsupported for {'' if sp is None else sp.kind!r}",
        ),
    )
    for bad, detail in checks:
        if bad:
            _cfg_err(f"Model {profile.name!r} {detail}")


def finalize_model_profile(profile: ModelProfile) -> ModelProfile:
    """Return an immutable ModelProfile with derived layer metadata populated."""
    if profile.sparse_attn is not None:
        conflicts = [
            f"{name}={val!r}"
            for name, default in (
                ("index_topk", 0),
                ("index_head_dim", 0),
                ("index_n_heads", 0),
                ("num_indexer_layers", 0),
                ("kv_compress_factor", 1.0),
            )
            if (val := getattr(profile, name)) != default
        ]
        if conflicts:
            _cfg_err(
                f"Model {profile.name!r} combines sparse_attn with legacy DSA/KV "
                f"compression fields: {', '.join(conflicts)}"
            )
    profile = replace(
        profile,
        residual_streams=(
            profile.hyper_connection.num_streams
            if profile.hyper_connection is not None
            else profile.residual_streams
        ),
        kv_dtype=canonical_kv_dtype(profile.kv_dtype),
    )
    _validate_profile_scalars(profile)
    _validate_profile_layer_refs(profile)
    n, has_exp = profile.num_layers, profile.num_experts > 0
    attn_layers = profile.num_attention_layers or (n - profile.num_linear_layers)
    moe = n * has_exp if profile.num_moe_layers < 0 else profile.num_moe_layers
    idx_layers = (
        0
        if not has_dsa_profile(profile)
        else (
            attn_layers
            if profile.num_indexer_layers <= 0
            else min(attn_layers, profile.num_indexer_layers)
        )
    )
    periodic = (
        profile.is_periodic and not (0 < moe < n) and not (0 < idx_layers < attn_layers)
    )
    w_dtype = profile.weight_dtype.strip().lower()
    def_act = "fp8" if w_dtype in (QUANT_SUB_8BIT_WEIGHT_DTYPES | {"int4"}) else w_dtype
    finalized = replace(
        profile,
        num_attention_layers=attn_layers,
        num_moe_layers=moe,
        num_indexer_layers=idx_layers,
        is_periodic=periodic,
        moe_intermediate_size=profile.moe_intermediate_size
        or (profile.intermediate_size * has_exp),
        weight_dtype=w_dtype,
        expert_dtype=(profile.expert_dtype or w_dtype).strip().lower(),
        act_dtype=(profile.act_dtype or def_act).strip().lower(),
        expert_act_dtype=profile.expert_act_dtype.strip().lower(),
        kv_dtype=profile.kv_dtype.strip().lower(),
        state_dtype=profile.state_dtype.strip().lower(),
        layer_families=profile.layer_families
        or _derive_layer_families(profile, attn_layers=attn_layers, moe_layers=moe),
    )
    _validate_dtype_fields(finalized)
    return finalized


def _parse_hf_int_scalar(val: object, key: str) -> int:
    """Parse one non-boolean exact integer scalar from an HF config value."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str) and val.strip():
        try:
            return int(val.strip())
        except ValueError as exc:
            msg = f"Invalid integer value for {key!r}: {val!r}"
            raise UnsupportedArchitectureError(msg) from exc
    _arch_err(f"Invalid integer value for {key!r}: {val!r}")


def _int_field(
    mapping: Mapping[str, object],
    keys: tuple[str, ...],
    *,
    default: int = 0,
    lo: int = 0,
) -> int:
    """Return the first present integer value matching `keys` in `mapping`."""
    for key in keys:
        if key not in mapping or mapping[key] is None:
            continue
        val = mapping[key]
        parsed = _parse_hf_int_scalar(val, key)
        if parsed < lo:
            _arch_err(f"Invalid integer value for {key!r}: {val!r}; expected >= {lo}")
        return parsed
    return default


def _require_opt_mapping(
    mapping: Mapping[str, object], key: str
) -> Mapping[str, object]:
    """Return mapping at `mapping[key]` or empty dict when absent/None; else fail."""
    val = mapping.get(key)
    if val is None:
        return {}
    parsed = as_mapping(val)
    if parsed is None:
        _arch_err(f"{key} must be a mapping, got {type(val).__name__}")
    return parsed


def _hf_bool_field(mapping: Mapping[str, object], key: str) -> bool:
    """Return a strict boolean flag from `mapping[key]` when present and non-None."""
    if (val := mapping.get(key)) is None:
        return False
    if type(val) is not bool:
        _arch_err(f"{key} must be a boolean, got {val!r}")
    return val


def default_serving_state_dtype(model_type: str) -> str:
    """Return the default TPU serving recurrent cache dtype for `model_type`."""
    normalized = model_type.strip().lower().removesuffix("_text")
    trait = MODEL_FAMILY_TRAITS.get(normalized)
    return trait.default_state_dtype if trait is not None else "bf16"


def _extract_text_subconfig(raw_config: Mapping[str, object]) -> Mapping[str, object]:
    """Extract and validate text sub-configuration from raw HF config."""
    raw_map = as_mapping(raw_config)
    if not raw_map:
        _arch_err("Empty HuggingFace config mapping")
    sub_config = as_mapping(raw_map.get("text_config"))
    if "text_config" in raw_map and sub_config is None:
        _arch_err("Multimodal config has non-mapping 'text_config'")
    text_config = sub_config if sub_config is not None else raw_map
    is_multimodal = "text_config" in raw_map or any(
        k in raw_map for k in MULTIMODAL_KEYS
    )
    if is_multimodal and not text_config.get("hidden_size"):
        _arch_err("Multimodal config missing extractable text_config.hidden_size")
    return text_config


def _is_periodic_schedule(flags: Sequence[bool]) -> bool:
    """Return whether `flags` matches a core `SwitchSlot` repeating cycle."""
    total = len(flags)
    if total == 0:
        return True
    flags_list, max_toggle_runs = list(flags), 2
    for period in range(1, total + 1):
        if total % period != 0:
            continue
        cycle = flags_list[:period]
        runs = 1 + sum(cycle[idx] != cycle[idx - 1] for idx in range(1, period))
        if cycle * (total // period) == flags_list and runs <= max_toggle_runs:
            return True
    return False


def _validated_layer_indices(
    raw_indices: object, key: str, num_layers: int, *, base: int = 0
) -> list[int] | None:
    """Validate non-empty `base`-indexed layer index sequences, or return None."""
    if raw_indices is None:
        return None
    seq = as_sequence(raw_indices)
    if seq is None:
        _arch_err(
            f"{key} must be a sequence of integers, got {type(raw_indices).__name__}"
        )
    if not seq:
        return None
    validated: list[int] = []
    seen: set[int] = set()
    upper_bound = num_layers + base
    for raw_idx in seq:
        if type(raw_idx) is not int or not (base <= raw_idx < upper_bound):
            _arch_err(f"{key} index {raw_idx!r} out of range [{base}, {upper_bound})")
        if raw_idx in seen:
            _arch_err(f"{key} contains duplicate layer index {raw_idx}")
        seen.add(raw_idx)
        validated.append(raw_idx)
    return validated


def _resolve_linear_schedule(
    text_config: Mapping[str, object],
    linear_config: Mapping[str, object],
    num_layers: int,
    raw_layer_types: tuple[object, ...] | None,
) -> tuple[int, bool]:
    """Resolve `(num_linear_layers, is_periodic)` from HF layer schedule fields."""
    if raw_layer_types:
        if len(raw_layer_types) != num_layers:
            _arch_err(
                f"layer_types len {len(raw_layer_types)} != "
                f"num_hidden_layers {num_layers}"
            )
        flags = [
            any(kind in str(layer_token).lower() for kind in ("lin", "gdn", "kda"))
            for layer_token in raw_layer_types
        ]
        return sum(flags), _is_periodic_schedule(flags)
    for key, is_linear in (("kda_layers", True), ("full_attn_layers", False)):
        raw_val = linear_config.get(key)
        if raw_val is not None and as_sequence(raw_val) is None:
            _arch_err(f"{key} must be a sequence, got {type(raw_val).__name__}")
        indices = _validated_layer_indices(raw_val, key, num_layers)
        if indices is not None:
            index_set = set(indices)
            flags = [
                (layer_idx in index_set) if is_linear else (layer_idx not in index_set)
                for layer_idx in range(num_layers)
            ]
            return sum(flags), _is_periodic_schedule(flags)
    interval = _int_field(text_config, ("full_attention_interval",))
    if interval >= MIN_INTERVAL and num_layers > 0:
        flags = [(layer_idx + 1) % interval != 0 for layer_idx in range(num_layers)]
        return sum(flags), _is_periodic_schedule(flags)
    return 0, True


def _compile_skip_pattern(pattern: str) -> Callable[[str], re.Match[str] | None]:
    """Compile one quantization skip pattern into a bound matcher."""
    if pattern.startswith("re:"):
        try:
            return re.compile(pattern.removeprefix("re:")).match
        except re.error as exc:
            msg = f"Invalid quantization skip pattern {pattern!r}: {exc}"
            raise UnsupportedArchitectureError(msg) from exc
    glob_body = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.compile(rf"(?:^|\.){glob_body}(?:\.|$)").search


def _quant_skips_attention(
    quant_map: Mapping[str, object], num_layers: int, full_attn_layers: int
) -> bool:
    """Return whether quantization skips query projections on full-attention layers."""
    patterns = [
        str(entry)
        for key in ("ignore", "modules_to_not_convert", "ignored_layers")
        for entry in (as_sequence(quant_map.get(key)) or ())
    ]
    if not patterns or full_attn_layers <= 0:
        return False
    matchers = tuple(_compile_skip_pattern(p) for p in patterns)
    covered = 0
    for idx in range(num_layers):
        if any(
            m(f"{pfx}.{idx}.self_attn.{proj}") is not None
            for pfx in ATTENTION_MODULE_PREFIXES
            for proj in ATTENTION_PROJECTION_NAMES
            for m in matchers
        ):
            covered += 1
            if covered >= full_attn_layers:
                return True
    return False


def _extract_compressed_tensors_weights(
    quant_map: Mapping[str, object],
) -> tuple[int, int]:
    """Extract `(bits, group_size)` from `config_groups.*.weights`."""
    bits = _int_field(quant_map, ("bits", "w_bit"))
    group_size = 0
    for group in (as_mapping(quant_map.get("config_groups")) or {}).values():
        group_map = as_mapping(group)
        if not (
            weights_map := as_mapping(group_map.get("weights")) if group_map else None
        ):
            continue
        bits = bits or _int_field(weights_map, ("num_bits",))
        group_size = group_size or _int_field(weights_map, ("group_size",))
        if bits > 0 and group_size > 0:
            break
    return bits, group_size


def _extract_quant_block_size(quant_map: Mapping[str, object]) -> int:
    """Parse and validate `weight_block_size` or `block_size` from `quant_map`."""
    parsed_block = 0
    for key in ("weight_block_size", "block_size"):
        raw_seq = quant_map.get(key)
        if raw_seq is None:
            continue
        seq = as_sequence(raw_seq)
        if not seq:
            _arch_err(f"{key} must be a non-empty sequence of positive ints")
        parsed_elems: list[int] = []
        for elem in seq:
            if isinstance(elem, bool) or not isinstance(elem, int) or elem <= 0:
                _arch_err(f"{key} entries must be positive ints, got {elem!r}")
            parsed_elems.append(elem)
        if parsed_block == 0:
            parsed_block = parsed_elems[-1]
    return parsed_block


def _extract_hf_torch_dtype(
    cfg_pair: tuple[Mapping[str, object], ...],
) -> tuple[str, bool]:
    """Extract and validate optional HF `dtype`/`torch_dtype` from config pair."""
    chosen: str | None = None
    for mapping in cfg_pair:
        for key in ("dtype", "torch_dtype"):
            if (raw_val := mapping.get(key)) is None:
                continue
            if type(raw_val) is not str or not raw_val.strip():
                _arch_err(f"Expected non-empty string for {key!r}, got {raw_val!r}")
            canonical = HF_TORCH_DTYPES.get(
                raw_val.strip().lower().removeprefix("torch.")
            )
            if canonical is None:
                _arch_err(
                    f"Unsupported torch_dtype={raw_val!r}; "
                    f"expected {sorted(HF_TORCH_DTYPES)}"
                )
            chosen = chosen or canonical
    return (chosen, True) if chosen is not None else ("bf16", False)


def _extract_quant_map(
    text_config: Mapping[str, object], raw_config: Mapping[str, object]
) -> tuple[Mapping[str, object], str]:
    """Extract and validate `quantization_config` mapping and `(method, format)`."""
    text_qcfg = _require_opt_mapping(text_config, "quantization_config")
    root_qcfg = _require_opt_mapping(raw_config, "quantization_config")
    quant_map = text_qcfg or root_qcfg
    q_method = str(quant_map.get("quant_method") or "").strip().lower()
    raw_format = quant_map.get("format")
    q_format = (
        str(raw_format).strip().lower()
        if raw_format is not None and str(raw_format).strip()
        else None
    )
    if quant_map and (q_method, q_format) not in SUPPORTED_QUANT_SCHEMES:
        supported = sorted(
            (method, fmt or "<none>") for method, fmt in SUPPORTED_QUANT_SCHEMES
        )
        _arch_err(
            f"Unsupported quantization_config scheme {(q_method, q_format)!r}; "
            f"supported: {supported}"
        )
    return quant_map, q_method


def _resolve_weight_block_k(
    quant_map: Mapping[str, object],
    text_config: Mapping[str, object],
    quant_method: str,
    bits_and_group: tuple[int, int],
    *,
    dense_unquantized: bool = False,
) -> int:
    """Resolve dense weight quantization block-k from HF config metadata."""
    bits, group_size = bits_and_group
    block_k = 0
    for key in ("weight_block_k", "block_k"):
        parsed_block_k = _hf_int_scalar(quant_map, key, default=0, lo=0)
        if parsed_block_k > 0:
            block_k = parsed_block_k
            break
    if not block_k:
        block_k = _hf_int_scalar(text_config, "weight_block_k", default=0, lo=0)
    if not block_k:
        block_k = _extract_quant_block_size(quant_map)
    if not block_k and not dense_unquantized:
        if (
            quant_method == SUB_BYTE_QUANT_GROUP_METHOD
            and 0 < bits < BITS_FP8
            and group_size > 0
        ):
            block_k = group_size
        elif (spec := QUANT_METHOD_SPECS.get(quant_method)) is not None:
            block_k = spec.default_block_k
    return block_k


def _validate_moe_quant_details(
    quant_map: Mapping[str, object],
    q_method: str,
    spec: _QuantMethodSpec,
    eff_expert: str,
    expert_weight_block_k: int | None,
) -> int | None:
    """Validate optional `moe_quant_format`, `group_size`, and NVFP4 block width."""
    if "moe_quant_format" in quant_map:
        raw_fmt = quant_map.get("moe_quant_format")
        if not isinstance(raw_fmt, str) or raw_fmt.strip().lower() != spec.moe_format:
            _arch_err(
                f"Unsupported {q_method} moe_quant_format={raw_fmt!r}; "
                f"expected {spec.moe_format!r}"
            )
        if eff_expert != spec.moe_expert_dtype:
            _arch_err(
                f"{q_method} moe_quant_format={spec.moe_format!r} requires "
                f"{spec.moe_expert_dtype} experts, "
                f"got expert_dtype={eff_expert or '<none>'!r}"
            )
    moe_group_size = 0
    if "group_size" in quant_map:
        if eff_expert != spec.moe_expert_dtype:
            _arch_err(
                f"{q_method} group_size is only valid for {spec.moe_expert_dtype} "
                f"experts, got expert_dtype={eff_expert or '<none>'!r}"
            )
        moe_group_size = _hf_int_scalar(quant_map, "group_size", default=0, lo=1)
        if moe_group_size != spec.moe_group_size:
            _arch_err(
                f"{q_method} with NVFP4 experts requires "
                f"group_size={spec.moe_group_size}, got {quant_map.get('group_size')!r}"
            )
    if eff_expert != spec.moe_expert_dtype:
        return expert_weight_block_k
    exp_bk = moe_group_size if expert_weight_block_k is None else expert_weight_block_k
    if exp_bk <= 0 or exp_bk != spec.moe_group_size:
        detail = (
            "positive group_size"
            if expert_weight_block_k is None and moe_group_size <= 0
            else f"expert_weight_block_k={spec.moe_group_size}, got {exp_bk}"
        )
        _arch_err(f"{q_method} with NVFP4 experts requires {detail}")
    return exp_bk


def _resolve_method_quant_metadata(
    quant_map: Mapping[str, object],
    q_method: str,
    raw_expert_dtype: str,
    expert_weight_block_k: int | None,
) -> tuple[str, int | None]:
    """Validate method-specific block/MoE quant metadata via `QUANT_METHOD_SPECS`."""
    spec = QUANT_METHOD_SPECS.get(q_method)
    raw_algo = quant_map.get("moe_quant_algo")
    if raw_algo is not None and not isinstance(raw_algo, str):
        _arch_err(f"moe_quant_algo must be a string, got {type(raw_algo).__name__}")
    moe_algo = (raw_algo or "").strip().lower()
    for key in ("moe_quant_algo", "moe_quant_format"):
        if key in quant_map and (spec is None or not spec.moe_algo):
            _arch_err(
                f"{key} is only valid with quant_method='mxfp8', "
                f"got {q_method or '<none>'!r}"
            )
    if spec is None or not spec.moe_algo:
        return raw_expert_dtype, expert_weight_block_k
    if spec.required_block_size is not None and (
        "weight_block_size" in quant_map or "block_size" in quant_map
    ):
        raw_bs = quant_map.get("weight_block_size", quant_map.get("block_size"))
        bs_seq = as_sequence(raw_bs)
        if (
            tuple(as_scalar_number(e) for e in bs_seq) if bs_seq else None
        ) != spec.required_block_size:
            expected_bs = [round(v) for v in spec.required_block_size]
            _arch_err(
                f"{q_method} requires weight_block_size={expected_bs}, got {raw_bs!r}"
            )
    if raw_expert_dtype and moe_algo and raw_expert_dtype != moe_algo:
        _arch_err(
            f"Conflicting expert_dtype={raw_expert_dtype!r} and "
            f"moe_quant_algo={moe_algo!r}"
        )
    if "moe_quant_algo" in quant_map and moe_algo != spec.moe_algo:
        _arch_err(
            f"Unsupported {q_method} moe_quant_algo={raw_algo!r}; "
            f"expected {spec.moe_algo!r}"
        )
    eff_expert = raw_expert_dtype or (
        spec.moe_expert_dtype if moe_algo == spec.moe_algo else ""
    )
    return eff_expert, _validate_moe_quant_details(
        quant_map, q_method, spec, eff_expert, expert_weight_block_k
    )


def _extract_expert_block_k_from_hf(
    quant_map: Mapping[str, object], text_config: Mapping[str, object]
) -> int | None:
    """Return optional non-negative `expert_weight_block_k` from HF mappings."""
    for mapping in (quant_map, text_config):
        if "expert_weight_block_k" in mapping:
            if mapping["expert_weight_block_k"] is None:
                _arch_err("expert_weight_block_k must be >= 0, got None")
            return _hf_int_scalar(mapping, "expert_weight_block_k", default=0, lo=0)
    return None


def _extract_quant_fields(
    text_config: Mapping[str, object],
    raw_config: Mapping[str, object],
    num_layers: int,
    full_attn_layers: int,
) -> _QuantFields:
    """Extract normalized quantization fields from HF config mappings."""
    quant_map, q_method = _extract_quant_map(text_config, raw_config)
    torch_dtype, has_torch_dtype = _extract_hf_torch_dtype((text_config, raw_config))
    bits, group_size = _extract_compressed_tensors_weights(quant_map)
    raw_act = _first_str((quant_map, text_config, raw_config), ("act_dtype",)).lower()
    activation_scheme = str(quant_map.get("activation_scheme") or "").strip().lower()
    if not raw_act and activation_scheme == "none":
        raw_act = torch_dtype
    raw_expert_dtype = _first_str(
        (quant_map, text_config, raw_config), ("expert_dtype",)
    ).lower()
    dense_unquantized = _quant_skips_attention(quant_map, num_layers, full_attn_layers)
    block_k = _resolve_weight_block_k(
        quant_map,
        text_config,
        q_method,
        (bits, group_size),
        dense_unquantized=dense_unquantized,
    )
    expert_weight_block_k = _extract_expert_block_k_from_hf(quant_map, text_config)
    if q_method == SUB_BYTE_QUANT_GROUP_METHOD and expert_weight_block_k is None:
        resolved_group = (
            group_size if 0 < bits < BITS_FP8 and group_size > 0 else MXFP4_BLOCK_K
        )
        if dense_unquantized:
            expert_weight_block_k = block_k if block_k > 0 else resolved_group
            block_k = 0
        elif not block_k:
            block_k = resolved_group
    raw_expert_dtype, expert_weight_block_k = _resolve_method_quant_metadata(
        quant_map, q_method, raw_expert_dtype, expert_weight_block_k
    )
    scale_format = str(quant_map.get("scale_fmt") or "").strip().lower()
    eff_exp_bk = block_k if expert_weight_block_k is None else expert_weight_block_k
    if (
        raw_expert_dtype == "fp4"
        and scale_format == "ue8m0"
        and eff_exp_bk == MXFP4_BLOCK_K
    ):
        raw_expert_dtype = "mxfp4"
    if dense_unquantized:
        if block_k > 0:
            if expert_weight_block_k is None:
                expert_weight_block_k = block_k
            block_k = 0
        elif (
            expert_weight_block_k is None
            and (
                not raw_expert_dtype
                or raw_expert_dtype in (QUANT_SUB_8BIT_WEIGHT_DTYPES | INT_QUANT_DTYPES)
            )
            and (q_spec := QUANT_METHOD_SPECS.get(q_method)) is not None
            and q_spec.default_block_k > 0
        ):
            expert_weight_block_k = q_spec.default_block_k
    return _QuantFields(
        torch_dtype=torch_dtype,
        quant_method=q_method,
        raw_weight_dtype=_first_str(
            (quant_map, text_config, raw_config), ("weight_dtype",)
        ).lower(),
        raw_expert_dtype=raw_expert_dtype,
        raw_activation_dtype=raw_act,
        weight_block_k=block_k,
        expert_weight_block_k=expert_weight_block_k,
        has_quant_config=bool(quant_map),
        has_explicit_torch_dtype=has_torch_dtype,
        dense_unquantized=dense_unquantized,
        activation_scheme=activation_scheme,
        quant_map=quant_map,
    )


def _infer_quant_dtypes_with_source(quant: _QuantFields) -> tuple[str, str, str]:
    """Infer `(weight_dtype, expert_dtype, dtype_source)` from quant metadata."""
    normalized_torch = quant.torch_dtype.lower().removeprefix("torch.")
    unquantized = HF_TORCH_DTYPES.get(normalized_torch, "bf16")
    quant_spec = QUANT_METHOD_SPECS.get(quant.quant_method)
    inferred = quant_spec.weight_dtype if quant_spec is not None else unquantized
    dense_default = unquantized if quant.dense_unquantized else inferred
    w_dtype = str(quant.raw_weight_dtype or dense_default).lower()
    exp_dtype = str(
        quant.raw_expert_dtype or (inferred if quant.dense_unquantized else w_dtype)
    ).lower()
    if quant.dense_unquantized:
        src = "quantization_config (experts); default (unquantized dense)"
    elif quant.raw_weight_dtype or quant.raw_expert_dtype or quant.has_quant_config:
        src = "quantization_config"
    elif quant.has_explicit_torch_dtype:
        src = "default (torch_dtype; no quantization_config)"
    else:
        src = "default (bf16 fallback; no quantization_config)"
    return w_dtype, exp_dtype, src


def _classify_indexer_schedule_entry(entry: object, layer_idx: int) -> bool:
    """Return whether one schedule entry marks a full indexer layer, or raise."""
    if isinstance(entry, str):
        norm = entry.strip().lower()
        if norm not in VALID_INDEXER_SCHEDULE_TOKENS:
            valid = sorted(VALID_INDEXER_SCHEDULE_TOKENS)
            _arch_err(
                f"Invalid indexer entry at layer {layer_idx}: {entry!r}; "
                f"expected {valid}"
            )
        return norm == "full"
    num = as_scalar_number(entry)
    if num is None or num < 0.0:
        _arch_err(
            f"Invalid numeric indexer entry at layer {layer_idx}: {entry!r}; "
            "expected >= 0"
        )
    return num > 0.0


def _resolve_indexer_layers(
    text_config: Mapping[str, object],
    num_layers: int,
    attn_layers: int,
    index_dims: tuple[int, int, int],
) -> int:
    """Resolve the count of full sparse-indexer layers from HF config keys."""
    if min(index_dims) <= 0:
        return 0
    if (explicit := _int_field(text_config, ("num_indexer_layers",))) > 0:
        return min(attn_layers, explicit)
    if (raw_sched := text_config.get("indexer_types")) is None:
        raw_sched = text_config.get("index_topk_pattern")
    if raw_sched is not None:
        seq = as_sequence(raw_sched)
        if seq is None or len(seq) != num_layers:
            _arch_err(
                f"Indexer schedule length must equal num_hidden_layers ({num_layers})"
            )
        full = sum(
            _classify_indexer_schedule_entry(entry, i) for i, entry in enumerate(seq)
        )
        if full <= 0:
            _arch_err("Indexer schedule must include at least one full indexer layer")
        return min(attn_layers, full)
    freq = _int_field(text_config, ("index_topk_freq",), default=1)
    offset = _int_field(text_config, ("index_skip_topk_offset",), default=0)
    if freq > 1:
        sched = sum(
            1 for i in range(num_layers) if i < offset or (i - offset + 1) % freq == 0
        )
        if sched <= 0:
            _arch_err(f"index_topk_freq={freq} selects zero indexer layers")
        return min(attn_layers, sched)
    return attn_layers


def _resolve_dsa_fields(
    text_config: Mapping[str, object], num_layers: int, attn_layers: int
) -> tuple[int, int, int, int]:
    """Return `(index_topk, index_head_dim, index_n_heads, num_indexer_layers)`."""
    dsa_map = _require_opt_mapping(text_config, "dsa_config")
    cfg: dict[str, object] = {**dsa_map, **text_config}
    if (dsa_layers := as_sequence(dsa_map.get("dsa_layers"))) and not cfg.get(
        "num_indexer_layers"
    ):
        cfg["num_indexer_layers"] = len(dsa_layers)
    dims = (
        _int_field(cfg, ("index_topk",)),
        _int_field(cfg, ("index_head_dim",)),
        _int_field(cfg, ("index_n_heads", "index_num_heads")),
    )
    return (*dims, _resolve_indexer_layers(cfg, num_layers, attn_layers, dims))


class _MoeDims(NamedTuple):
    """Structured MoE geometry dimensions extracted from HuggingFace `text_config`."""

    num_experts: int
    top_k: int
    intermediate_size: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_moe_layers: int


def _extract_moe_dims(
    text_config: Mapping[str, object], num_layers: int, hidden_size: int
) -> _MoeDims:
    """Return structured MoE dimensions from HuggingFace `text_config`."""
    num_experts = _int_field(
        text_config, ("num_experts", "n_routed_experts", "num_local_experts")
    )
    raw_mlp_only = text_config.get("mlp_only_layers")
    if raw_mlp_only is not None and as_sequence(raw_mlp_only) is None:
        _arch_err("mlp_only_layers must be a sequence")
    mlp_only = _validated_layer_indices(raw_mlp_only, "mlp_only_layers", num_layers)
    raw_freq = text_config.get("moe_layer_freq")
    if raw_freq is not None and not (type(raw_freq) is int and raw_freq == 1):
        freq_seq = as_sequence(raw_freq)
        if freq_seq is None:
            _arch_err(f"moe_layer_freq must be 1 or a sequence, got {raw_freq!r}")
        if num_layers > 0 and len(freq_seq) != num_layers:
            _arch_err(
                f"moe_layer_freq length ({len(freq_seq)}) != "
                f"num_hidden_layers ({num_layers})"
            )
        for entry in freq_seq:
            if not (type(entry) is bool or (type(entry) is int and entry >= 0)):
                _arch_err(
                    "moe_layer_freq entries must be booleans or non-negative "
                    f"integers, got {entry!r}"
                )
        dense_prefix = max(0, num_layers - sum(1 for entry in freq_seq if entry))
    elif text_config.get("first_k_dense_replace") is not None:
        dense_prefix = _int_field(text_config, ("first_k_dense_replace",))
    else:
        dense_prefix = len(mlp_only) if mlp_only is not None else 0
    if num_layers > 0 and dense_prefix > num_layers:
        _arch_err(
            f"first_k_dense_replace ({dense_prefix}) > num_hidden_layers ({num_layers})"
        )
    moe_layers = max(0, num_layers - dense_prefix) * (num_experts > 0)
    default_ffn = (
        0 if (num_layers > 0 and moe_layers == num_layers) else 4 * hidden_size
    )
    raw_inter = _int_field(text_config, ("intermediate_size",), default=default_ffn)
    moe_inter = _int_field(
        text_config,
        ("moe_intermediate_size", "latent_moe_dim"),
        default=raw_inter * (num_experts > 0),
    )
    inter = _int_field(text_config, ("dense_intermediate_size",), default=raw_inter)
    n_shared = _int_field(text_config, ("n_shared_experts", "num_shared_experts"))
    shared_inter = _int_field(
        text_config,
        ("shared_expert_intermediate_size", "shared_intermediate_size"),
        default=n_shared * moe_inter,
    )
    top_k = _int_field(
        text_config, ("num_experts_per_tok", "num_experts_per_token")
    ) * (num_experts > 0)
    return _MoeDims(num_experts, top_k, inter, moe_inter, shared_inter, moe_layers)


def _hf_int_scalar(
    mapping: Mapping[str, object],
    key: str,
    *,
    default: int = 0,
    lo: int = 0,
    field_name: str | None = None,
) -> int:
    """Parse an optional HF scalar integer `>= lo`, raising architecture error."""
    raw_value = mapping.get(key)
    if raw_value is None:
        return default
    label = key if field_name is None else field_name
    try:
        return checked_int(raw_value, label, lo=lo)
    except errors.MegakernelConfigError as exc:
        msg = str(exc)
        raise UnsupportedArchitectureError(msg) from exc


def _reject_none_hc_fields(text_config: Mapping[str, object]) -> None:
    """Fail when any hyper-connection HF config key is explicitly None."""
    for key in ("hc_count", "hc_lowrank", "hc_mult", "hc_sinkhorn_iters"):
        if key in text_config and text_config[key] is None:
            _arch_err(f"{key} must be an integer, got None")


def _hf_int_tuple(raw_entry: object, field_name: str) -> tuple[int, ...]:
    """Parse an integer sequence via `specs.int_tuple`, raising architecture errors."""
    try:
        return int_tuple(raw_entry, field_name)
    except errors.MegakernelConfigError as exc:
        msg = str(exc)
        raise UnsupportedArchitectureError(msg) from exc


def _build_csa_owners(
    sources: Sequence[int],
    field_name: str,
    ratios: Sequence[int],
    num_layers: int,
    owner_spec: tuple[int, int, int, float | None, SparseCacheReplication],
) -> tuple[SparseCacheOwner, ...]:
    """Construct CSA2 KV or index owner descriptors across consumer layer ranges."""
    rec_elems, cand_src, cand_cap, elem_b, replication = owner_spec
    raw = _validated_layer_indices(sources, field_name, num_layers)
    if raw is None:
        return ()
    srcs = sorted(raw)
    owners: list[SparseCacheOwner] = []
    for pos, src in enumerate(srcs):
        stop = srcs[pos + 1] if pos + 1 < len(srcs) else num_layers
        users = tuple(
            l_idx
            for l_idx in range(src, stop)
            if not ratios or (l_idx < len(ratios) and ratios[l_idx] > 0)
        )
        ratio = float(ratios[src]) if src < len(ratios) and ratios[src] > 0 else 1.0
        cap = cand_cap if (cand_cap > 0 and src > cand_src) else None
        owners.append(
            SparseCacheOwner(
                src,
                ratio,
                rec_elems,
                elem_b,
                float(WORD_ALIGN_BYTES),
                replication,
                users,
                cap,
            )
        )
    return tuple(owners)


def _parse_hf_qsa(
    cfg: Mapping[str, object], index_budget: int
) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Query-Selected Sparse Attention (QSA) from HF `text_config`."""
    r = _hf_int_scalar(
        cfg, "indexer_compress_ratio", default=QSA_DEFAULT_INDEX_COMPRESS_RATIO, lo=1
    )
    ih = _hf_int_scalar(cfg, "indexer_n_heads", default=QSA_DEFAULT_INDEX_HEADS, lo=1)
    ikvh = _hf_int_scalar(cfg, "indexer_kv_heads", default=1, lo=1)
    idim = _hf_int_scalar(
        cfg, "indexer_head_dim", default=DEFAULT_SPARSE_INDEXER_DIM, lo=1
    )
    try:
        spec = SparseAttnSpec(
            "qsa", 0, 0.0, (), (index_budget // r + 1) * r - 1, ih, ikvh, idim, r
        )
    except errors.MegakernelConfigError as exc:
        raise UnsupportedArchitectureError(str(exc)) from exc
    return spec, SPARSE_ATTN_POLICIES["qsa"].default_dcp_span, 0


def _parse_hf_csa(
    cfg: Mapping[str, object],
    attention_geometry: tuple[int, int, int, int],
    kv_sources: Sequence[int],
    *,
    model_type: str = "",
) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Compressed Sparse Attention v2 (CSA2) with Sliding Window Attention."""
    n_l, kvh, hd, olora = attention_geometry
    idx_srcs = _hf_int_tuple(
        cfg.get("index_source_layer_ids"), "index_source_layer_ids"
    )
    ratios = _hf_int_tuple(cfg.get("compress_ratios"), "compress_ratios")
    if any(v < 0 for v in ratios):
        _arch_err("compress_ratios entries must be non-negative")
    if ratios and len(ratios) < n_l:
        _arch_err(f"compress_ratios length ({len(ratios)}) < num_hidden_layers ({n_l})")
    ratios = ratios[:n_l]

    def _ci(k: str, d: int = 0, lo: int = 0) -> int:
        """Read bounded integer field `k` from HF CSA config."""
        return _hf_int_scalar(cfg, k, default=d, lo=lo)

    shared_mqa = kvh == 1 and olora > 0
    kv_elems_per_head = (1 if shared_mqa else 2) * hd
    kv_elems = kv_elems_per_head * max(1, kvh)
    idx_dim = _ci("index_head_dim", DEFAULT_SPARSE_INDEXER_DIM, 1)
    cand_src = _ci("candidate_source_layer_id")
    if n_l > 0 and cand_src >= n_l:
        _arch_err(f"candidate_source_layer_id ({cand_src}) not in [0, {n_l})")
    scan_cap = _ci("candidate_topk_blocks") * _ci("candidate_block_size")
    kv_owners = _build_csa_owners(
        kv_sources,
        "kv_source_layer_ids",
        ratios,
        n_l,
        (kv_elems_per_head, 0, 0, None, "kv_head_group"),
    )
    if ratios and any(not o.users for o in kv_owners):
        _arch_err(
            "compress_ratios assigns zero active users to kv_source_layer_ids owner"
        )
    idx_owners = _build_csa_owners(
        idx_srcs,
        "index_source_layer_ids",
        ratios,
        n_l,
        (idx_dim, cand_src, scan_cap, 1.0, "per_rank"),
    )
    if ratios and any(not o.users for o in idx_owners):
        _arch_err(
            "compress_ratios assigns zero active users to index_source_layer_ids owner"
        )
    win = _ci("sliding_window")
    ring_b = (
        sum(ceil(o.record_tokens) for o in kv_owners if o.record_tokens > 1.0)
        * kv_elems
        * FP32_BYTES
    )
    mt = (
        (model_type or str(cfg.get("model_type") or ""))
        .strip()
        .lower()
        .removesuffix("_text")
    )
    ced_b = _ci(
        "ced_boundary", n_l // 2 if n_l > 0 and mt in CED_HALF_DEPTH_MODEL_TYPES else 0
    )
    if n_l > 0 and ced_b >= n_l:
        _arch_err(f"ced_boundary ({ced_b}) must lie in [0, num_layers={n_l})")
    try:
        spec = SparseAttnSpec(
            kind="csa",
            window_tokens=win,
            window_bytes_per_token=float(kv_elems * BF16_BYTES) if win > 0 else 0.0,
            window_layers=tuple(range(n_l)) if win > 0 else (),
            select_tokens=_ci("index_topk"),
            index_heads=_ci("index_n_heads"),
            index_dim=idx_dim,
            kv_owners=kv_owners,
            index_owners=idx_owners,
            shared_kv_mqa=shared_mqa,
            kv_owner_ring_bytes_per_req=ring_b,
        )
    except errors.MegakernelConfigError as exc:
        raise UnsupportedArchitectureError(str(exc)) from exc
    return spec, SPARSE_ATTN_POLICIES["csa"].default_dcp_span, ced_b


def _validate_hf_msa_mapping(
    raw_sa: object,
) -> tuple[bool, Mapping[str, object] | None]:
    """Validate HF `sparse_attention_config` and return `(enabled, map)`."""
    if raw_sa is None:
        return False, None
    if (sa_cfg := as_mapping(raw_sa)) is None:
        _arch_err(
            f"sparse_attention_config must be a mapping, got {type(raw_sa).__name__}"
        )
    pfx = "sparse_attention_config"
    try:
        reject_unknown_keys(sa_cfg, HF_SPARSE_ATTENTION_CONFIG_KEYS, pfx)
        if (raw_use := sa_cfg.get("use_sparse_attention")) is None:
            _arch_err(f"{pfx} missing required 'use_sparse_attention'")
        use_sp = scalar_bool(raw_use, f"{pfx}.use_sparse_attention")
        if (raw_f := sa_cfg.get("sparse_attention_freq")) is not None:
            freq = _hf_int_tuple(raw_f, f"{pfx}.sparse_attention_freq")
            if not freq or any(e < 0 for e in freq) or (use_sp and sum(freq) == 0):
                _arch_err(f"{pfx}.sparse_attention_freq invalid")
        raw_d = sa_cfg.get("sparse_disable_index_value")
        if raw_d is not None and not isinstance(raw_d, bool):
            flags = _hf_int_tuple(raw_d, f"{pfx}.sparse_disable_index_value")
            if not flags or any(f not in (0, 1) for f in flags):
                _arch_err(
                    f"{pfx}.sparse_disable_index_value must be bool or 0/1 sequence"
                )
        if (raw_sc := sa_cfg.get("sparse_score_type")) is not None and not scalar_str(
            raw_sc, f"{pfx}.sparse_score_type"
        ).strip():
            _arch_err(f"{pfx}.sparse_score_type must be non-empty")
    except errors.MegakernelConfigError as exc:
        raise UnsupportedArchitectureError(str(exc)) from exc
    return use_sp, sa_cfg


def _parse_hf_msa(sa_map: Mapping[str, object]) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Multi-Scale Sparse Attention (MSA) from HF `sparse_attention_config`."""

    def _m(k: str, d: int = 0, lo: int = 0) -> int:
        """Read non-negative integer field `k` from `sa_map`."""
        return _hf_int_scalar(
            sa_map, k, default=d, lo=lo, field_name=f"sparse_attention_config.{k}"
        )

    blk = _m("sparse_block_size", MSA_DEFAULT_BLOCK_SIZE, lo=1)
    forced = _m("sparse_init_block") + _m("sparse_local_block", 1)
    topk = max(forced, _m("sparse_topk_blocks", MSA_DEFAULT_TOPK_BLOCKS))
    ih, idim = (
        _m("sparse_num_index_heads", MSA_DEFAULT_INDEX_HEADS),
        _m("sparse_index_dim", DEFAULT_SPARSE_INDEXER_DIM),
    )
    spec = SparseAttnSpec(
        kind="msa", select_tokens=topk * blk, index_heads=ih, index_dim=idim
    )
    return spec, SPARSE_ATTN_POLICIES["msa"].default_dcp_span, 0


def _parse_hf_sparse_attn(
    cfg: Mapping[str, object],
    attention_geometry: tuple[int, int, int, int],
    *,
    model_type: str = "",
) -> tuple[SparseAttnSpec | None, DcpSpan, int]:
    """Parse sparse attention geometry (QSA, CSA2+SWA, or MSA) from HF config."""
    n_l = attention_geometry[0]
    budget = _hf_int_scalar(cfg, "indexer_budget", default=0, lo=0)
    kv_srcs = _hf_int_tuple(cfg.get("kv_source_layer_ids"), "kv_source_layer_ids")
    use_msa, sa_cfg = _validate_hf_msa_mapping(cfg.get("sparse_attention_config"))
    has_qsa, has_csa = budget > 0, bool(kv_srcs)
    if sum((has_qsa, has_csa, use_msa)) > 1:
        _arch_err(
            "Conflicting sparse attention specs: at most one of QSA/CSA/MSA allowed"
        )
    if has_csa:
        return _parse_hf_csa(cfg, attention_geometry, kv_srcs, model_type=model_type)
    ced_b = _hf_int_scalar(cfg, "ced_boundary", default=0, lo=0)
    if n_l > 0 and ced_b >= n_l:
        _arch_err(f"ced_boundary ({ced_b}) must lie in [0, num_layers={n_l})")
    kind: SparseAttnKind | None = (
        "qsa" if has_qsa else ("msa" if use_msa and sa_cfg else None)
    )
    if kind is not None and not SPARSE_ATTN_POLICIES[kind].allows_ced and ced_b > 0:
        _arch_err(
            f"ced_boundary > 0 is not supported for sparse attention kind {kind!r}"
        )
    if kind == "qsa":
        return _parse_hf_qsa(cfg, budget)
    if kind == "msa" and sa_cfg is not None:
        return _parse_hf_msa(sa_cfg)
    return None, "kv_heads", ced_b


def _parse_hf_hyper_connection(
    text_config: Mapping[str, object],
) -> HyperConnectionSpec | None:
    """Parse low-rank HyperConnection or Sinkhorn mHC spec from HF `text_config`."""
    _reject_none_hc_fields(text_config)
    hc_n = _hf_int_scalar(text_config, "hc_count", default=1, lo=1)
    hc_lr = _hf_int_scalar(text_config, "hc_lowrank", default=0, lo=0)
    mhc_n = _hf_int_scalar(text_config, "hc_mult", default=1, lo=1)
    sink = _hf_int_scalar(text_config, "hc_sinkhorn_iters", default=0, lo=0)
    has_hc_mult, has_sink = "hc_mult" in text_config, "hc_sinkhorn_iters" in text_config
    has_hc_lr, has_hc_n = "hc_lowrank" in text_config, "hc_count" in text_config
    if ((hc_n > 1 or hc_lr > 0) and (has_hc_mult or has_sink)) or (
        (mhc_n > 1 or sink > 0) and (has_hc_n or has_hc_lr)
    ):
        _arch_err(
            "Conflicting HyperConnection ('hc_count'/'hc_lowrank') and "
            "mHC ('hc_mult'/'hc_sinkhorn_iters') config fields"
        )
    if (hc_n > 1 and (not has_hc_lr or hc_lr <= 0)) or (hc_lr > 0 and hc_n <= 1):
        _arch_err(
            "Partial lowrank HyperConnection config requires "
            "hc_count > 1 and hc_lowrank > 0"
        )
    if (mhc_n > 1 and (not has_sink or sink <= 0)) or (sink > 0 and mhc_n <= 1):
        _arch_err("Partial mHC config requires hc_mult > 1 and hc_sinkhorn_iters > 0")
    if hc_n > 1 and hc_lr > 0:
        return HyperConnectionSpec(
            kind="lowrank", num_streams=hc_n, lowrank_dim=hc_lr, has_final_mixer=True
        )
    if mhc_n > 1 and sink > 0:
        return HyperConnectionSpec(kind="mhc", num_streams=mhc_n, sinkhorn_iters=sink)
    return None


@lru_cache(maxsize=4096)
def _is_prime(value: int) -> bool:
    """Return True when integer `value` is prime."""
    p2, p3 = 2, 3
    if value < p2:
        return False
    return value == p2 or bool(
        value % p2 and all(value % d for d in range(p3, math.isqrt(value) + 1, p2))
    )


def _ple_layer_row_counts(
    text_config: Mapping[str, object],
    ple_layer_count: int,
    ple_dim: int,
) -> tuple[tuple[int, ...], int]:
    """Return `(per_layer_padded_rows, col_dim)` for PLE n-gram tables."""
    if ple_layer_count <= 0 or ple_dim <= 0:
        return (), 0
    base = _hf_int_scalar(text_config, "ngram_vocab_size_base", default=0, lo=0)
    ngram_size = _hf_int_scalar(text_config, "ngram_size", default=3, lo=2)
    heads_per_ngram = _hf_int_scalar(text_config, "heads_per_ngram", default=8, lo=1)
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if ple_dim % ngram_heads != 0:
        _arch_err(f"ple_embed_dim ({ple_dim}) must be divisible by {ngram_heads}")
    if base <= 0:
        return (0,) * ple_layer_count, ple_dim // ngram_heads
    div = _hf_int_scalar(
        text_config, "make_ngram_vocab_size_divisible_by", default=128, lo=1
    )
    layer_rows: list[int] = []
    prime = base - 1
    for _ in range(ple_layer_count):
        layer_sum = 0
        for _ in range(ngram_heads):
            prime += 1
            while not _is_prime(prime):
                prime += 1
            layer_sum += prime
        layer_rows.append(ceil(layer_sum / div) * div)
    return tuple(layer_rows), ple_dim // ngram_heads


def compute_ple_table_bytes(
    text_config: Mapping[str, object],
    ple_layer_count: int,
    ple_dim: int,
    *,
    elem_bytes: float = 1.0,
) -> int:
    """Derive PLE table bytes from n-gram primes (see `models/qwen4_exp`)."""
    if elem_bytes <= 0.0 or not math.isfinite(elem_bytes):
        _arch_err(f"PLE elem_bytes must be positive and finite, got {elem_bytes!r}")
    layer_rows, col_dim = _ple_layer_row_counts(text_config, ple_layer_count, ple_dim)
    return round(sum(layer_rows) * col_dim * elem_bytes)


def _model_dtype_elem_bytes(model_dtype: str) -> int:
    """Return integer element byte width for an HF config model dtype string."""
    norm = HF_TORCH_DTYPES.get(model_dtype.strip().lower().removeprefix("torch."))
    eb = DTYPE_BYTES.get(norm) if norm is not None else None
    if eb is None or eb < 1.0 or not float(eb).is_integer():
        _arch_err(f"Unsupported HF model dtype for PLE state: {model_dtype!r}")
    return int(eb)


def _is_ple_fp8_skipped(quant_map: Mapping[str, object], layer_idx: int) -> bool:
    """Return whether FP8 `ignored_layers` / `modules_to_not_convert` skips PLE."""
    raw = quant_map.get("ignored_layers")
    if not raw:
        raw = quant_map.get("modules_to_not_convert")
    ignored_seq = as_sequence(raw) or ()
    ignored = tuple(entry for entry in ignored_seq if type(entry) is str)
    if not ignored:
        return False
    ignored_set = frozenset(ignored)
    for root in ("model.layers", "model.language_model.layers"):
        prefix = f"{root}.{layer_idx}.ple.ple_embedding.ngram_embedding"
        shard_prefix = f"{prefix}.shard_"
        if prefix in ignored_set or any(
            entry.startswith(shard_prefix) for entry in ignored
        ):
            return True
    return False


def _resolve_ple_elem_bytes(
    text_config: Mapping[str, object],
    quant_map: Mapping[str, object],
    quant_method: str,
    *,
    layer_idx: int,
) -> float:
    """Resolve PLE n-gram table element bytes matching `from_quant_config`."""
    raw_ple_dt = text_config.get("ple_embedding_dtype")
    if raw_ple_dt is not None:
        if raw_ple_dt == "nvfp4":
            return DTYPE_BYTES["nvfp4"]
        if raw_ple_dt == "float8_e4m3fn":
            return 1.0
        _arch_err(
            f"Unsupported ple_embedding_dtype={raw_ple_dt!r}; "
            "expected 'nvfp4' or 'float8_e4m3fn'"
        )
    if not quant_map and not quant_method:
        return float(BF16_BYTES)
    q_method = quant_method.strip().lower()
    if q_method == "fp8":
        return float(BF16_BYTES) if _is_ple_fp8_skipped(quant_map, layer_idx) else 1.0
    # CompressedTensorsConfig, MXFP8, and other supported schemes stay unquantized BF16.
    return float(BF16_BYTES)


@dataclass(frozen=True, slots=True)
class _HfHostTableContext:
    """Geometry, stream, and quantization context for HF host tables."""

    num_layers: int
    hidden_size: int
    model_dtype: str = "bf16"
    streams: int = 1
    quant_map: Mapping[str, object] = MappingProxyType({})
    quant_method: str = ""


def _parse_hf_ple_table(
    text_config: Mapping[str, object],
    ctx: _HfHostTableContext,
) -> HostTableBreakSpec | None:
    """Parse optional 1-based Per-Layer Embedding (PLE) table spec from HF config."""
    raw_ids = _hf_int_tuple(text_config.get("ple_layer_ids"), "ple_layer_ids")
    valid_ids = _validated_layer_indices(
        raw_ids, "ple_layer_ids", ctx.num_layers, base=1
    )
    if valid_ids is None:
        return None
    layers = tuple(sorted(lid - 1 for lid in valid_ids))
    dim = _hf_int_scalar(text_config, "ple_embed_dim", default=ctx.hidden_size, lo=1)
    conv_k = _hf_int_scalar(text_config, "ple_conv_kernel_size", default=4, lo=1)
    ngram = _hf_int_scalar(text_config, "ngram_size", default=3, lo=2)
    n_ple = len(layers)
    layer_elem_bytes = tuple(
        _resolve_ple_elem_bytes(
            text_config, ctx.quant_map, ctx.quant_method, layer_idx=lid
        )
        for lid in layers
    )
    uniform_dtype = len(set(layer_elem_bytes)) == 1
    elem_b = layer_elem_bytes[0] if uniform_dtype else sum(layer_elem_bytes) / n_ple
    if uniform_dtype:
        table_bytes_total = compute_ple_table_bytes(
            text_config, n_ple, dim, elem_bytes=elem_b
        )
        per_layer_bytes: tuple[int, ...] = ()
        per_layer_elems: tuple[float, ...] = ()
    else:
        layer_rows, col_dim = _ple_layer_row_counts(text_config, n_ple, dim)
        per_layer_bytes = tuple(
            round(rows * col_dim * layer_eb)
            for rows, layer_eb in zip(layer_rows, layer_elem_bytes, strict=True)
        )
        table_bytes_total = sum(per_layer_bytes)
        per_layer_elems = tuple(float(layer_eb) for layer_eb in layer_elem_bytes)
    conv_b = (
        (conv_k - 1)
        * ngram
        * ctx.hidden_size
        * ctx.streams
        * _model_dtype_elem_bytes(ctx.model_dtype)
    )
    return HostTableBreakSpec(
        name="ple",
        layers=layers,
        table_bytes_total=table_bytes_total,
        h2d_bytes_per_token=float(dim) * sum(layer_elem_bytes),
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=n_ple * (conv_b + (ngram - 1) * INT32_BYTES),
        dense_proj_params=n_ple * (ctx.streams + 1) * ctx.hidden_size * dim,
        replicated_projection=True,
        lookup_elem_bytes=elem_b,
        layer_table_bytes=per_layer_bytes,
        layer_elem_bytes=per_layer_elems,
    )


def _parse_hf_engram_tables(
    text_config: Mapping[str, object],
    num_layers: int,
    hidden_size: int,
    *,
    streams: int = 1,
) -> tuple[HostTableBreakSpec, ...]:
    """Parse optional 0-based Engram embedding table specs from HF config."""
    raw_ids = _hf_int_tuple(text_config.get("engram_layer_ids"), "engram_layer_ids")
    layers = _validated_layer_indices(raw_ids, "engram_layer_ids", num_layers)
    if layers is None:
        return ()
    rows = _hf_int_tuple(
        text_config.get("engram_num_embeddings"), "engram_num_embeddings"
    )
    if len(rows) != len(layers):
        _arch_err(f"engram_num_embeddings len ({len(rows)}) != {len(layers)}")
    for r in rows:
        if r < 0:
            _arch_err(f"engram_num_embeddings entries must be >= 0, got {r}")
    orders = _hf_int_scalar(text_config, "engram_max_ngram_size", default=4, lo=2) - 1
    heads = _hf_int_scalar(text_config, "engram_n_heads", default=8, lo=1)
    hdim = _hf_int_scalar(text_config, "engram_head_dim", default=256, lo=1)
    proj_p = orders * heads * hdim * (streams + 1) * hidden_size
    row_b = hdim + ceil(hdim / ENGRAM_SCALE_BLOCK_SIZE)
    h2d_b = float(orders * heads * row_b)
    return tuple(
        HostTableBreakSpec(
            name=f"engram_l{lid}",
            layers=(lid,),
            table_bytes_total=rows[i] * row_b,
            h2d_bytes_per_token=h2d_b,
            hbm_resident=False,
            shard_axis="dp_local",
            dense_proj_params=proj_p,
        )
        for i, lid in enumerate(layers)
    )


def _parse_hf_host_tables(
    text_config: Mapping[str, object],
    ctx: _HfHostTableContext,
) -> tuple[HostTableBreakSpec, ...]:
    """Parse PLE and Engram embedding lookup tables from HF `text_config`."""
    ple = _parse_hf_ple_table(text_config, ctx)
    return ((ple,) if ple is not None else ()) + _parse_hf_engram_tables(
        text_config, ctx.num_layers, ctx.hidden_size, streams=ctx.streams
    )


def _validate_hf_profile(
    profile: ModelProfile, raw_layer_types: tuple[object, ...] | None
) -> None:
    """Validate normalized HF ModelProfile architecture, geometry, and tokens."""
    base_mt = profile.model_type.strip().lower().removesuffix("_text")
    if not base_mt or base_mt not in SUPPORTED_MODEL_TYPES:
        repos = ", ".join(SUPPORTED_REPOSITORIES)
        _arch_err(
            f"Unsupported architecture model_type {profile.model_type!r}. "
            f"Supported repositories: {repos}. See {ONBOARDING_DOC_REF}."
        )
    for k, v in (
        ("num_hidden_layers", profile.num_layers),
        ("hidden_size", profile.hidden_size),
        ("num_attention_heads", profile.num_attention_heads),
    ):
        if v < 1:
            _arch_err(f"HuggingFace config missing causal-LM geometry key {k!r} >= 1")
    n = profile.num_layers
    checks = (
        (
            profile.num_linear_layers > n,
            f"num_linear_layers ({profile.num_linear_layers}) > "
            f"num_hidden_layers ({n})",
        ),
        (
            not (0 <= profile.num_moe_layers <= n),
            f"num_moe_layers ({profile.num_moe_layers}) must lie in "
            f"[0, num_hidden_layers={n}]",
        ),
        (
            profile.num_kv_heads < 0
            or profile.num_kv_heads > profile.num_attention_heads,
            f"Invalid num_kv_heads ({profile.num_kv_heads}) for "
            f"num_attention_heads ({profile.num_attention_heads})",
        ),
        (
            profile.head_dim < MIN_HEAD_DIM or profile.head_dim % MIN_HEAD_DIM != 0,
            f"Invalid head_dim ({profile.head_dim}): must be >= {MIN_HEAD_DIM} "
            f"and divisible by {MIN_HEAD_DIM}",
        ),
        (
            profile.num_linear_layers > 0
            and (profile.linear_key_heads < 1 or profile.linear_value_heads < 1),
            "Model with linear-attention layers missing GDN/KDA key/value head counts",
        ),
    )
    for bad, msg in checks:
        if bad:
            _arch_err(msg)
    if raw_layer_types is not None:
        bad_tokens = [
            str(e) for e in raw_layer_types if str(e) not in VALID_LAYER_TOKENS
        ]
        if bad_tokens:
            _arch_err(
                f"Unknown layer_type {bad_tokens[0]!r}; "
                f"supported: {sorted(VALID_LAYER_TOKENS)}"
            )


def _resolve_hf_attn_output_gate(text_config: Mapping[str, object]) -> bool:
    """Resolve and validate HF attention output gate flags and gate type string."""
    attn_gate = _hf_bool_field(text_config, "attn_output_gate")
    mla_gate = _hf_bool_field(text_config, "mla_use_output_gate")
    raw_attention_output_gate = text_config.get("attention_output_gate")
    if raw_attention_output_gate is not None:
        try:
            has_attention_output_gate = scalar_bool(
                raw_attention_output_gate, "text_config.attention_output_gate"
            )
        except errors.MegakernelConfigError as exc:
            msg = str(exc)
            raise UnsupportedArchitectureError(msg) from exc
    else:
        has_attention_output_gate = False
    raw_gate = text_config.get("output_gate_type")
    has_output_gate_type = False
    if raw_gate is not None:
        if not isinstance(raw_gate, str):
            _arch_err(
                "Unsupported text_config.output_gate_type="
                f"{raw_gate!r}: expected a string"
            )
        gate_text = raw_gate.strip().lower()
        if gate_text in ENABLED_OUTPUT_GATE_TYPES:
            has_output_gate_type = True
        elif gate_text not in DISABLED_OUTPUT_GATE_TYPES:
            allowed_gate_types = sorted(
                ENABLED_OUTPUT_GATE_TYPES | DISABLED_OUTPUT_GATE_TYPES
            )
            _arch_err(
                f"Unsupported text_config.output_gate_type={raw_gate!r}; "
                f"expected {allowed_gate_types}"
            )
    return attn_gate or mla_gate or has_attention_output_gate or has_output_gate_type


def parse_hf_config_profile(
    raw_config: Mapping[str, object], *, name: str = "model"
) -> ModelProfile:
    """Parse a HuggingFace config mapping without enforcing preset identity."""
    text_config = _extract_text_subconfig(raw_config)
    model_type = _first_str((text_config, raw_config), ("model_type",)).strip().lower()
    for cfg_map in (text_config, raw_config):
        if cfg_map.get("vocab_size") is not None:
            _int_field(cfg_map, ("vocab_size",), lo=1)
    linear_config = _require_opt_mapping(text_config, "linear_attn_config")
    raw_lt = text_config.get("layer_types")
    raw_layer_types: tuple[object, ...] | None = None
    if raw_lt is not None:
        raw_layer_types = as_sequence(raw_lt)
        if not raw_layer_types:
            _arch_err("layer_types must be a non-empty sequence of strings")
        if any(type(tok) is not str for tok in raw_layer_types):
            _arch_err("layer_types entries must be strings")
    num_layers = _int_field(text_config, ("num_hidden_layers",))
    hidden_size = _int_field(text_config, ("hidden_size",))
    num_heads = _int_field(text_config, ("num_attention_heads",))
    num_lin, is_periodic = _resolve_linear_schedule(
        text_config, linear_config, num_layers, raw_layer_types
    )
    merged_linear_config: dict[str, object] = {**linear_config, **text_config}
    moe_dims = _extract_moe_dims(text_config, num_layers, hidden_size)
    attn_layers = max(0, num_layers - num_lin)
    quant = _extract_quant_fields(text_config, raw_config, num_layers, attn_layers)
    num_kv_heads = _int_field(text_config, ("num_key_value_heads",), default=num_heads)
    head_dim = _int_field(
        text_config,
        ("v_head_dim", "head_dim"),
        default=hidden_size // num_heads if num_heads else 0,
    )
    o_lora_rank = _hf_int_scalar(text_config, "o_lora_rank", default=0, lo=0)
    o_groups = _hf_int_scalar(text_config, "o_groups", default=1, lo=1)
    sparse_attn, dcp_span, ced_boundary = _parse_hf_sparse_attn(
        text_config,
        (num_layers, num_kv_heads, head_dim, o_lora_rank),
        model_type=model_type,
    )
    hyper_connection = _parse_hf_hyper_connection(text_config)
    host_tables = _parse_hf_host_tables(
        text_config,
        _HfHostTableContext(
            num_layers=num_layers,
            hidden_size=hidden_size,
            model_dtype=quant.torch_dtype,
            streams=hyper_connection.num_streams if hyper_connection is not None else 1,
            quant_map=quant.quant_map,
            quant_method=quant.quant_method,
        ),
    )
    idx_topk, index_head_dim, idx_nheads, idx_layers = (
        (0, 0, 0, 0)
        if sparse_attn is not None
        else _resolve_dsa_fields(text_config, num_layers, attn_layers)
    )
    w_dtype, exp_dtype, dtype_src = _infer_quant_dtypes_with_source(quant)
    resolved_exp_bk = (
        MXFP4_BLOCK_K
        if exp_dtype == "mxfp4" and quant.expert_weight_block_k is None
        else quant.expert_weight_block_k
    )
    has_attn_gate = _resolve_hf_attn_output_gate(text_config)
    exp_act = (
        "fp8"
        if (
            not quant.raw_activation_dtype
            and quant.dense_unquantized
            and w_dtype in ("bf16", "fp16", "fp32")
            and exp_dtype == "fp8"
            and quant.activation_scheme == "dynamic"
        )
        else ""
    )
    profile = ModelProfile(
        name=name,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=moe_dims.intermediate_size,
        num_linear_layers=num_lin,
        linear_key_heads=_int_field(
            merged_linear_config,
            ("linear_num_key_heads", "num_key_heads", "num_k_heads", "num_heads"),
        ),
        linear_value_heads=_int_field(
            merged_linear_config,
            ("linear_num_value_heads", "num_value_heads", "num_v_heads", "num_heads"),
        ),
        linear_key_dim=_int_field(
            merged_linear_config,
            ("linear_key_head_dim", "key_head_dim", "head_k_dim"),
            default=128,
        ),
        linear_value_dim=_int_field(
            merged_linear_config,
            ("linear_value_head_dim", "value_head_dim", "head_v_dim"),
            default=128,
        ),
        linear_conv_kernel=_int_field(
            merged_linear_config,
            ("linear_conv_kernel_dim", "short_conv_kernel_size"),
            default=4,
        ),
        num_experts=moe_dims.num_experts,
        top_k=moe_dims.top_k,
        moe_intermediate_size=moe_dims.moe_intermediate_size,
        shared_expert_intermediate_size=moe_dims.shared_expert_intermediate_size,
        num_moe_layers=moe_dims.num_moe_layers,
        kv_lora_rank=_int_field(text_config, ("kv_lora_rank",)),
        q_lora_rank=_int_field(text_config, ("q_lora_rank",)),
        qk_nope_head_dim=_int_field(text_config, ("qk_nope_head_dim",)),
        qk_rope_head_dim=_int_field(text_config, ("qk_rope_head_dim",)),
        index_topk=idx_topk,
        index_head_dim=index_head_dim,
        index_n_heads=idx_nheads,
        num_indexer_layers=idx_layers,
        routed_expert_hidden_size=_int_field(
            text_config, ("routed_expert_hidden_size",)
        ),
        is_periodic=is_periodic,
        weight_dtype=w_dtype,
        expert_dtype=exp_dtype,
        act_dtype=str(quant.raw_activation_dtype or "").lower(),
        weight_block_k=quant.weight_block_k,
        expert_weight_block_k=resolved_exp_bk,
        # Apply TPU serving cache policy rather than HF mamba_ssm_dtype.
        state_dtype=default_serving_state_dtype(model_type),
        model_type=model_type,
        has_attn_output_gate=has_attn_gate,
        dtype_source=dtype_src,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        ced_boundary=ced_boundary,
        dcp_span=dcp_span,
        expert_act_dtype=exp_act,
        sparse_attn=sparse_attn,
        hyper_connection=hyper_connection,
        host_tables=host_tables,
    )
    _validate_hf_profile(profile, raw_layer_types)
    try:
        return finalize_model_profile(profile)
    except errors.MegakernelConfigError as exc:
        if isinstance(exc, UnsupportedArchitectureError):
            raise
        raise UnsupportedArchitectureError(str(exc)) from exc


def _parse_preset_owner_list(
    raw_entries: object, field_name: str
) -> tuple[SparseCacheOwner, ...]:
    """Parse an optional sequence of `SparseCacheOwner` mappings from JSON."""
    if raw_entries is None:
        return ()
    if (seq := as_sequence(raw_entries)) is None:
        _cfg_err(f"{field_name} must be a sequence, got {type(raw_entries).__name__}")
    owner_keys = frozenset(f.name for f in fields(SparseCacheOwner))
    out: list[SparseCacheOwner] = []
    for i, item in enumerate(seq):
        if (m := as_mapping(item)) is None:
            _cfg_err(f"{field_name}[{i}] must be a mapping, got {type(item).__name__}")
        reject_unknown_keys(m, owner_keys, f"{field_name}[{i}]")
        out.append(
            dataclass_from_mapping(SparseCacheOwner, m, ctx_prefix=f"{field_name}[{i}]")
        )
    return tuple(out)


def _parse_preset_sparse_attn(raw_entry: object) -> SparseAttnSpec | None:
    """Parse optional `SparseAttnSpec` dictionary from `models.json`."""
    if raw_entry is None:
        return None
    if (mapping := as_mapping(raw_entry)) is None:
        _cfg_err(f"sparse_attn must be a mapping, got {type(raw_entry).__name__}")
    reject_unknown_keys(
        mapping, frozenset(f.name for f in fields(SparseAttnSpec)), "sparse_attn"
    )
    return dataclass_from_mapping(
        SparseAttnSpec,
        mapping,
        {
            "kv_owners": lambda p, k, _d: _parse_preset_owner_list(
                p.get(k), "sparse_attn.kv_owners"
            ),
            "index_owners": lambda p, k, _d: _parse_preset_owner_list(
                p.get(k), "sparse_attn.index_owners"
            ),
        },
        ctx_prefix="sparse_attn",
    )


def parse_preset_hyper_connection(raw_entry: object) -> HyperConnectionSpec | None:
    """Parse optional `HyperConnectionSpec` dictionary from `models.json`."""
    if raw_entry is None:
        return None
    mapping = as_mapping(raw_entry)
    if mapping is None:
        _cfg_err(f"hyper_connection must be a mapping, got {type(raw_entry).__name__}")
    reject_unknown_keys(mapping, PRESET_HYPER_CONNECTION_KEYS, "hyper_connection")
    return dataclass_from_mapping(
        HyperConnectionSpec, mapping, ctx_prefix="hyper_connection"
    )


def _parse_preset_host_tables(raw_entry: object) -> tuple[HostTableBreakSpec, ...]:
    """Parse optional `HostTableBreakSpec` entries from `models.json`."""
    if raw_entry is None:
        return ()
    if (seq := as_sequence(raw_entry)) is None:
        _cfg_err(f"host_tables must be a sequence, got {type(raw_entry).__name__}")
    out: list[HostTableBreakSpec] = []
    for i, item in enumerate(seq):
        pfx = f"host_tables[{i}]"
        if (tbl := as_mapping(item)) is None:
            _cfg_err(f"{pfx} must be a mapping, got {type(item).__name__}")
        reject_unknown_keys(tbl, PRESET_HOST_TABLE_KEYS, pfx)
        out.append(
            dataclass_from_mapping(
                HostTableBreakSpec,
                tbl,
                {
                    "layers": lambda p, k, _d, q=pfx: int_tuple(p.get(k), f"{q}.{k}"),
                    "shard_axis": lambda p, k, d, q=pfx: scalar_str(
                        p.get(k, d), f"{q}.{k}"
                    ),
                },
                defaults={"h2d_bytes_per_token": 0.0},
                ctx_prefix=pfx,
            )
        )
    return tuple(out)


def _preset_to_model_profile(slug: str, entry: Mapping[str, object]) -> ModelProfile:
    """Construct and validate a ModelProfile from one `models.json` preset entry."""
    model_type = str(entry.get("model_type", ""))
    enriched: dict[str, object] = {
        **entry,
        "name": slug,
        "dtype_source": f"preset ({slug})",
    }
    profile = finalize_model_profile(
        dataclass_from_mapping(
            ModelProfile,
            enriched,
            {
                "sparse_attn": lambda payload, key, _default: _parse_preset_sparse_attn(
                    payload.get(key)
                ),
                "hyper_connection": lambda payload, key, _default: (
                    parse_preset_hyper_connection(payload.get(key))
                ),
                "host_tables": lambda payload, key, _default: _parse_preset_host_tables(
                    payload.get(key)
                ),
            },
            defaults={"state_dtype": default_serving_state_dtype(model_type)},
            ctx_prefix=f"Preset {slug!r}",
        )
    )
    allowed = SUPPORTED_ONCHIP_FAMILIES | STRUCTURAL_LAYER_TAGS
    unmodeled = [fam for fam in profile.layer_families if fam not in allowed]
    if unmodeled:
        _arch_err(f"Preset {slug!r} contains unpriced layer families: {unmodeled}")
    return profile


def load_model_presets() -> tuple[
    Mapping[str, ModelProfile], Mapping[str, str], Mapping[str, str], Mapping[str, str]
]:
    """Load and validate shipped presets, aliases, sources, and dtype bases."""
    payload = json.loads((PRESETS_DIR / "models.json").read_text("utf-8"))
    presets: dict[str, ModelProfile] = {}
    sources: dict[str, str] = {}
    dtype_basis: dict[str, str] = {}
    for slug, entry in payload["presets"].items():
        basis_val = str(entry.get("dtype_basis", ""))
        if basis_val not in PRESET_DTYPE_BASES:
            valid = sorted(PRESET_DTYPE_BASES)
            _cfg_err(
                f"Preset {slug!r} dtype_basis must be one of {valid}, got {basis_val!r}"
            )
        dtype_basis[slug] = basis_val
        sources[slug] = str(entry.get("source", f"models.json:{slug}"))
        presets[slug] = _preset_to_model_profile(slug, entry)
    aliases = {str(k): str(v) for k, v in payload["aliases"].items()}
    return (
        MappingProxyType(presets),
        MappingProxyType(aliases),
        MappingProxyType(sources),
        MappingProxyType(dtype_basis),
    )


def _repo_id_from_source(source: str) -> str:
    """Extract `org/repo` from a preset source string."""
    return next((item for item in source.split() if "/" in item), source)


(
    MODEL_PRESETS,
    REGISTERED_MODEL_ALIASES,
    MODEL_PRESET_SOURCES,
    MODEL_PRESET_DTYPE_BASIS,
) = load_model_presets()
SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    p.model_type.strip().lower().removesuffix("_text")
    for p in MODEL_PRESETS.values()
    if p.model_type
)
SUPPORTED_REPOSITORIES: tuple[str, ...] = tuple(
    _repo_id_from_source(MODEL_PRESET_SOURCES[slug]) for slug in MODEL_PRESETS
)
SUPPORTED_REPOSITORY_IDS: frozenset[str] = frozenset(
    repo.strip("/").lower() for repo in SUPPORTED_REPOSITORIES
)
SUPPORTED_WEIGHT_OVERRIDE_DTYPES: frozenset[str] = frozenset(
    {"bf16"} | {preset.weight_dtype for preset in MODEL_PRESETS.values()}
)
SUPPORTED_EXPERT_OVERRIDE_DTYPES: frozenset[str] = frozenset(
    SUPPORTED_WEIGHT_OVERRIDE_DTYPES
    | {preset.expert_dtype for preset in MODEL_PRESETS.values() if preset.expert_dtype}
)
if not SUPPORTED_EXPERT_OVERRIDE_DTYPES.issubset(CANONICAL_WEIGHT_BLOCK_K):
    missing = sorted(SUPPORTED_EXPERT_OVERRIDE_DTYPES - set(CANONICAL_WEIGHT_BLOCK_K))
    err_msg = (
        f"CANONICAL_WEIGHT_BLOCK_K missing supported expert override dtypes: {missing}"
    )
    raise RuntimeError(err_msg)
CANONICAL_EXPERT_BLOCK_K_BY_DTYPE: Mapping[str, int] = MappingProxyType(
    {d: CANONICAL_WEIGHT_BLOCK_K[d] for d in sorted(SUPPORTED_EXPERT_OVERRIDE_DTYPES)}
)


@dataclass(frozen=True)
class ParallelLayout:
    """One serving role's 6-axis mesh: parallel degrees, sequence sharding, groups."""

    tp: int
    ep: int
    dp: int = 1
    pp: int = 1
    dcp: int = 1
    pcp: int = 1
    spec_tokens: int = 0
    layer_groups: tuple[int, ...] = ()
    execution: ExecutionMode = "full"
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] = ()

    def __post_init__(self) -> None:
        """Validate mesh degrees, spec tokens, groups, execution mode, overrides."""
        for name in ("tp", "ep", "dp", "pp", "dcp", "pcp"):
            checked_int(getattr(self, name), f"ParallelLayout.{name}", lo=1)
        checked_int(self.spec_tokens, "ParallelLayout.spec_tokens", lo=0)
        for idx, count in enumerate(self.layer_groups):
            checked_int(count, f"ParallelLayout.layer_groups[{idx}]", lo=1)
        if self.execution not in VALID_EXECUTION_MODES:
            valid = sorted(VALID_EXECUTION_MODES)
            msg = f"ParallelLayout.execution must be in {valid}, got {self.execution!r}"
            _cfg_err(msg)
        validate_table_overrides_tuple(
            self.host_table_hbm_overrides, "ParallelLayout.host_table_hbm_overrides"
        )

    @property
    def effective_execution(self) -> ExecutionMode:
        """Return this layout's step execution mode."""
        return self.execution

    @property
    def effective_host_table_hbm_overrides(self) -> tuple[tuple[str, bool], ...]:
        """Return this layout's host-table HBM residency overrides."""
        return tuple(sorted(self.host_table_hbm_overrides))

    def label(self) -> str:
        """Return the layout as `TP8 x EP8 x DCP4`, omitting degree-1 axes."""
        return format_parallel_layout_label(self)

    def submodule_label(self) -> str:
        """Return the attention mesh and the routed-expert mesh as one label."""
        attention = replace(self, ep=1).label()
        if self.ep <= 1:
            return f"Attn: {attention} \u00b7 MoE: TP{self.tp}"
        inner_tp = max(1, self.tp // gcd(self.ep, self.tp))
        moe = f"EP{self.ep}" if inner_tp == 1 else f"TP{inner_tp} x EP{self.ep}"
        return f"Attn: {attention} \u00b7 MoE: {moe}"


@dataclass(frozen=True)
class DeploymentPreset:
    """Shipped 6-axis prefill and decode reference layouts for one model."""

    decode: ParallelLayout
    prefill: ParallelLayout
    saturation: ParallelLayout | None = None
    prefill_windows: tuple[int, ...] = ()
    source: str = ""

    def named_layouts(self) -> tuple[tuple[str, ParallelLayout], ...]:
        """Return shipped role labels paired with their ParallelLayout."""
        layouts = [("decode", self.decode), ("prefill", self.prefill)]
        if self.saturation is not None:
            layouts.append(("saturation", self.saturation))
        return tuple(layouts)


def parse_parallel_layout(raw: Mapping[str, object]) -> ParallelLayout:
    """Parse a 6-axis `ParallelLayout` mapping from `deployments.json`."""
    return dataclass_from_mapping(
        ParallelLayout,
        raw,
        field_parsers={
            "host_table_hbm_overrides": lambda p, k, d: d
            if p.get(k) is None
            else parse_host_table_hbm_overrides(p.get(k))
        },
        defaults=ParallelLayout(tp=1, ep=1),
        ctx_prefix="parallel_layout",
    )


def load_deployment_presets() -> Mapping[str, DeploymentPreset]:
    """Load deployment layout presets from JSON."""
    raw_deps = json.loads((PRESETS_DIR / "deployments.json").read_text("utf-8"))[
        "deployments"
    ]
    deployments: dict[str, DeploymentPreset] = {}
    for slug, entry in raw_deps.items():
        src = str(entry.get("source", f"deployments.json:{slug}"))
        sat_map = as_mapping(entry.get("saturation"))
        deployments[slug] = DeploymentPreset(
            decode=parse_parallel_layout(entry["decode"]),
            prefill=parse_parallel_layout(entry["prefill"]),
            saturation=parse_parallel_layout(sat_map) if sat_map is not None else None,
            prefill_windows=int_tuple(entry.get("prefill_windows"), "prefill_windows"),
            source=src,
        )
    return MappingProxyType(deployments)


DEPLOYMENT_PRESETS = load_deployment_presets()


def get_deployment_preset(model_name: str) -> DeploymentPreset | None:
    """Return the shipped `DeploymentPreset` matching `model_name`, ignoring case."""
    return DEPLOYMENT_PRESETS.get(model_name.strip().lower())


def preset_layout_for(
    preset: DeploymentPreset,
    *,
    phase: Phase,
    dp: int = 1,
) -> ParallelLayout:
    """Select the canonical `prefill`, `saturation`, or `decode` layout for `phase`."""
    if phase == "prefill":
        return preset.prefill
    if phase in ("decode", "verify", "mixed"):
        sat = preset.saturation
        if sat is not None and dp > 1:
            return sat
        return preset.decode
    msg = (
        f"Unsupported phase={phase!r} for preset_layout_for; "
        "expected one of ('decode', 'prefill', 'mixed', 'verify')"
    )
    raise errors.MegakernelConfigError(msg)


def canonicalize_model_name(raw_name: str) -> str:
    """Resolve `raw_name` via `resolve_model_profile` to its canonical preset name."""
    return resolve_model_profile(raw_name).name.strip().lower()


def _identity_view(profile: ModelProfile) -> ModelProfile:
    """Return `profile` with non-geometric fields blanked for preset matching."""
    return replace(
        finalize_model_profile(profile),
        name="",
        weight_dtype="",
        expert_dtype="",
        act_dtype="",
        expert_act_dtype="",
        kv_dtype="",
        state_dtype="",
        weight_block_k=0,
        expert_weight_block_k=None,
        dtype_source="",
        layer_families=(),
        model_type=profile.model_type.strip().lower().removesuffix("_text"),
    )


def match_preset_by_geometry(profile: ModelProfile) -> str | None:
    """Return the shipped preset matching `profile` geometry and config dtypes."""
    finalized = finalize_model_profile(profile)
    wanted = _identity_view(finalized)
    for preset_name, preset in MODEL_PRESETS.items():
        if _identity_view(preset) != wanted:
            continue
        if MODEL_PRESET_DTYPE_BASIS[preset_name] == "config" and (
            preset.weight_dtype.lower() != finalized.weight_dtype.lower()
            or preset.expert_dtype.lower() != finalized.expert_dtype.lower()
        ):
            continue
        return preset_name
    return None


def _adopt_matching_preset_name(profile: ModelProfile) -> ModelProfile:
    """Rename a config-derived profile to its matching shipped preset or fail closed."""
    if (preset_name := match_preset_by_geometry(profile)) is not None:
        return replace(profile, name=preset_name)
    repos = ", ".join(SUPPORTED_REPOSITORIES)
    _arch_err(
        f"Config {profile.name!r} (model_type={profile.model_type!r}) matches no "
        f"validated preset by geometry and config dtypes. Supported repositories: "
        f"{repos}. See {ONBOARDING_DOC_REF}."
    )


def _validated_precision_overrides(overrides: DtypeOverrides) -> dict[str, str]:
    """Normalize and validate non-None precision override flags."""
    normalized: dict[str, str] = {}
    for field_name in (
        "weight_dtype",
        "expert_dtype",
        "act_dtype",
        "expert_act_dtype",
        "kv_dtype",
        "state_dtype",
    ):
        if (raw_val := overrides.get(field_name)) is None:
            continue
        if not isinstance(raw_val, str):
            _cfg_err(f"{field_name} must be a string, got {type(raw_val).__name__}")
        cleaned = raw_val.strip().lower()
        normalized[field_name] = (
            canonical_kv_dtype(cleaned) if field_name == "kv_dtype" else cleaned
        )
    for field_name, allowed in (
        ("weight_dtype", SUPPORTED_WEIGHT_OVERRIDE_DTYPES),
        ("expert_dtype", SUPPORTED_EXPERT_OVERRIDE_DTYPES),
    ):
        if (val := normalized.get(field_name)) is not None and val not in allowed:
            _arch_err(f"Unsupported {field_name}={val!r}; supported: {sorted(allowed)}")
    for act_field in ("act_dtype", "expert_act_dtype"):
        if (
            val := normalized.get(act_field)
        ) is not None and val not in VALID_ACT_DTYPES:
            _cfg_err(
                f"Unsupported {act_field}={val!r}; expected {sorted(VALID_ACT_DTYPES)}"
            )
    return {k: _require_known_dtype(v, k) for k, v in normalized.items()}


def _resolve_precision_dtypes(
    model_profile: ModelProfile, normalized: Mapping[str, str]
) -> tuple[str, str, str, str]:
    """Resolve effective weight, expert, activation, and expert-act dtypes."""
    cur_weight = model_profile.weight_dtype.strip().lower()
    cur_expert = (model_profile.expert_dtype or cur_weight).strip().lower()
    cur_act = model_profile.act_dtype.strip().lower()
    cur_expert_act = model_profile.expert_act_dtype.strip().lower()
    resolved_weight = normalized.get("weight_dtype", cur_weight)
    weight_changed = resolved_weight != cur_weight
    distinct_exp = bool(model_profile.expert_dtype and cur_expert != cur_weight)
    if (expert_override := normalized.get("expert_dtype")) is not None:
        resolved_expert = expert_override
    elif weight_changed and not distinct_exp:
        resolved_expert = resolved_weight
    else:
        resolved_expert = cur_expert
    if (act_override := normalized.get("act_dtype")) is not None:
        resolved_act = act_override
    elif weight_changed:
        resolved_act = (
            "fp8"
            if resolved_weight in QUANT_SUB_8BIT_WEIGHT_DTYPES
            else resolved_weight
        )
    else:
        resolved_act = cur_act
    if (expert_act_override := normalized.get("expert_act_dtype")) is not None:
        resolved_expert_act = expert_act_override
    elif resolved_act != cur_act or (
        resolved_expert != cur_expert
        and resolved_expert not in (QUANT_SUB_8BIT_WEIGHT_DTYPES | INT_QUANT_DTYPES)
    ):
        resolved_expert_act = ""
    else:
        resolved_expert_act = cur_expert_act
    return resolved_weight, resolved_expert, resolved_act, resolved_expert_act


def resolve_precision(
    model_profile: ModelProfile, overrides: DtypeOverrides
) -> ModelProfile:
    """Resolve precision overrides with isolated block sizes and field provenance."""
    normalized = _validated_precision_overrides(overrides)
    if not normalized:
        return model_profile
    cur_weight = model_profile.weight_dtype.strip().lower()
    cur_expert = (model_profile.expert_dtype or cur_weight).strip().lower()
    resolved_weight, resolved_expert, resolved_act, resolved_expert_act = (
        _resolve_precision_dtypes(model_profile, normalized)
    )
    weight_changed = resolved_weight != cur_weight
    expert_changed = resolved_expert != cur_expert
    prev_fields = {
        "weight_dtype": cur_weight,
        "expert_dtype": cur_expert,
        "act_dtype": model_profile.act_dtype.strip().lower(),
        "expert_act_dtype": model_profile.expert_act_dtype.strip().lower(),
        "kv_dtype": model_profile.kv_dtype.strip().lower(),
        "state_dtype": model_profile.state_dtype.strip().lower(),
    }
    resolved_fields = {k: normalized.get(k, v) for k, v in prev_fields.items()}
    resolved_fields["weight_dtype"] = resolved_weight
    resolved_fields["expert_dtype"] = resolved_expert
    resolved_fields["act_dtype"] = resolved_act
    resolved_fields["expert_act_dtype"] = resolved_expert_act
    changed_fields = [k for k, v in resolved_fields.items() if v != prev_fields[k]]
    if not changed_fields:
        return model_profile
    if expert_changed:
        if resolved_expert not in CANONICAL_EXPERT_BLOCK_K_BY_DTYPE:
            _arch_err(
                f"Unsupported expert_dtype={resolved_expert!r}: missing canonical "
                f"block_k entry (known: {sorted(CANONICAL_EXPERT_BLOCK_K_BY_DTYPE)})"
            )
        resolved_expert_block_k: int | None = CANONICAL_EXPERT_BLOCK_K_BY_DTYPE[
            resolved_expert
        ]
    elif weight_changed and model_profile.expert_weight_block_k is None:
        resolved_expert_block_k = model_profile.weight_block_k
    else:
        resolved_expert_block_k = model_profile.expert_weight_block_k
    flag_label = f"flag ({', '.join(changed_fields)})"
    if weight_changed or not model_profile.dtype_source.startswith("default"):
        dtype_source = flag_label
    else:
        dtype_source = f"{model_profile.dtype_source}; {flag_label}"
    updated = replace(
        model_profile,
        weight_dtype=resolved_fields["weight_dtype"],
        expert_dtype=resolved_fields["expert_dtype"],
        act_dtype=resolved_fields["act_dtype"],
        expert_act_dtype=resolved_fields["expert_act_dtype"],
        kv_dtype=resolved_fields["kv_dtype"],
        state_dtype=resolved_fields["state_dtype"],
        weight_block_k=(
            CANONICAL_WEIGHT_BLOCK_K[resolved_weight]
            if weight_changed
            else model_profile.weight_block_k
        ),
        expert_weight_block_k=resolved_expert_block_k,
        dtype_source=dtype_source,
    )
    _validate_dtype_fields(updated)
    return updated


def model_profile_from_hf_config(
    raw_config: Mapping[str, object],
    name: str = "model",
    **overrides: Unpack[DtypeOverrides],
) -> ModelProfile:
    """Parse and validate a HuggingFace config mapping into a shipped preset profile."""
    matched = _adopt_matching_preset_name(
        parse_hf_config_profile(raw_config, name=name)
    )
    if any(val is not None for val in overrides.values()):
        return resolve_precision(matched, overrides)
    return matched


def resolve_hf_snapshot_config(
    repo_id: str, hf_home: Path | None = None
) -> Path | None:
    """Resolve newest snapshot config.json for a HuggingFace repository."""
    raw_target = repo_id.strip()
    if "/" not in raw_target or raw_target.endswith(".json"):
        return None
    org_repo = raw_target.strip("/").replace("/", "--")
    home = hf_home or (Path.home() / ".cache" / "huggingface")
    for root in (home / "hub", home):
        repo_dir = root / f"models--{org_repo}"
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            cand = snapshots_dir / ref_main.read_text("utf-8").strip() / "config.json"
            if cand.is_file():
                return cand
        snaps = sorted(
            snapshots_dir.glob("*/config.json"),
            key=lambda p: (p.stat().st_mtime_ns, p.parent.name),
        )
        if snaps:
            return snaps[-1]
    return None


def _load_json_mapping(config_path: Path) -> Mapping[str, object]:
    """Read and decode a JSON object file, raising `MegakernelConfigError` on error."""
    try:
        parsed: object = load_strict_json(config_path.read_text("utf-8"))
    except (json.JSONDecodeError, ValueError) as exc:
        msg = f"Invalid JSON in config file {config_path}: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    mapping = as_mapping(parsed)
    if mapping is None:
        msg = f"Config file {config_path} must contain a JSON object"
        raise errors.MegakernelConfigError(msg)
    return mapping


def resolve_model_profile(
    target: object, **overrides: Unpack[DtypeOverrides]
) -> ModelProfile:
    """Resolve a ModelProfile from a preset, repo alias, dict, or config path."""
    has_overrides = any(val is not None for val in overrides.values())
    if type(target) is ModelProfile:
        return resolve_precision(target, overrides) if has_overrides else target
    if isinstance(target, Mapping):
        return model_profile_from_hf_config(target, name="model", **overrides)
    raw = str(target).strip()
    path = Path(raw)
    if path.is_file():
        return model_profile_from_hf_config(
            _load_json_mapping(path),
            name=path.parent.name or path.stem,
            **overrides,
        )
    cfg_file = path / "config.json"
    if not raw.endswith(".json") and cfg_file.is_file():
        return model_profile_from_hf_config(
            _load_json_mapping(cfg_file),
            name=path.name or cfg_file.stem,
            **overrides,
        )
    tail = raw.lower().strip("/").split("/")[-1]
    alias_allowed = "/" not in raw or raw.strip("/").lower() in SUPPORTED_REPOSITORY_IDS
    if (
        alias_allowed
        and (preset_key := REGISTERED_MODEL_ALIASES.get(tail)) is not None
        and not raw.endswith(".json")
    ):
        return resolve_precision(MODEL_PRESETS[preset_key], overrides)
    if (snap := resolve_hf_snapshot_config(raw)) is not None:
        return model_profile_from_hf_config(
            _load_json_mapping(snap), name=tail, **overrides
        )
    repos = ", ".join(SUPPORTED_REPOSITORIES)
    _arch_err(
        f"Unregistered model or missing config path: {target!r}. Registered presets: "
        f"{sorted(MODEL_PRESETS)}; supported repositories: {repos}. See "
        f"{ONBOARDING_DOC_REF}."
    )
