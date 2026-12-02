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
from dataclasses import dataclass, replace
from math import ceil, gcd
from pathlib import Path
from typing import NoReturn, TypedDict, Unpack, cast, get_args

from vllm_torchtpu.megakernel.core import errors

from .constants import (
    BF16_BYTES,
    BITS_FP8,
    CANONICAL_WEIGHT_BLOCK_K,
    CED_HALF_DEPTH_MODEL_TYPES,
    DTYPE_BYTES,
    ENGRAM_SCALE_BLOCK_SIZE,
    FP8_DTYPES,
    FP32_BYTES,
    FP32_RECURRENT_STATE_MODEL_TYPES,
    INDEXER_SCALE_BLOCK_SIZE,
    INT32_BYTES,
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
    HostTableShardAxis,
    HyperConnectionKind,
    SparseAttnKind,
    SparseCacheReplication,
    canonical_kv_dtype,
)
from .specs import (
    HostTableBreakSpec,
    HyperConnectionSpec,
    SparseAttnSpec,
    SparseCacheOwner,
    _checked_int,
    as_mapping,
    as_scalar_number,
    as_sequence,
    format_parallel_layout_label,
    int_tuple,
    parse_host_table_hbm_overrides,
    reject_unknown_keys,
    scalar_bool,
    scalar_float,
    scalar_int,
    scalar_str,
    validate_table_overrides_tuple,
)


class UnsupportedArchitectureError(errors.MegakernelConfigError, ValueError):
    """Raised when a model preset or HuggingFace config is unsupported or malformed."""


ONBOARDING_DOC_REF = "src/vllm_torchtpu/megakernel/advisor/README.md (Adding a Model)"
HF_TORCH_DTYPES: Mapping[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
}
ATTENTION_MODULE_PREFIXES: tuple[str, ...] = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
)
ATTENTION_PROJECTION_NAMES: tuple[str, ...] = ("q_proj", "q_a_proj")
VALID_INDEXER_SCHEDULE_TOKENS: frozenset[str] = frozenset({"full", "shared", "none"})
SUB_BYTE_QUANT_GROUP_METHOD = "compressed-tensors"
SUPPORTED_QUANT_SCHEMES: frozenset[tuple[str, str | None]] = frozenset(
    {
        ("fp8", None),
        ("mxfp8", None),
        (SUB_BYTE_QUANT_GROUP_METHOD, "mxfp4-pack-quantized"),
    }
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
    }
)
PRESET_SPARSE_ATTN_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "window_tokens",
        "window_bytes_per_token",
        "window_layers",
        "select_tokens",
        "index_heads",
        "index_kv_heads",
        "index_dim",
        "index_compress_ratio",
        "kv_owners",
        "index_owners",
        "shared_kv_mqa",
        "kv_owner_ring_bytes_per_req",
    }
)
PRESET_SPARSE_OWNER_KEYS: frozenset[str] = frozenset(
    {
        "layer",
        "record_tokens",
        "record_elems",
        "elem_bytes",
        "record_overhead_bytes",
        "replication",
        "users",
        "max_scan_records",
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
QUANT_SUB_8BIT_WEIGHT_DTYPES: frozenset[str] = FP8_DTYPES | frozenset(
    {"nvfp4", "mxfp4", "fp4"}
)
DTYPE_BASIS_PHRASES: Mapping[str, str] = {"config": "dtypes from the cited config"}
PRESET_DTYPE_BASES: frozenset[str] = frozenset(DTYPE_BASIS_PHRASES)
VALID_EXECUTION_MODES: frozenset[str] = frozenset(get_args(ExecutionMode))
PRESET_REQUIRED_INT_KEYS: tuple[str, ...] = (
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
)
PRESET_OPTIONAL_INT_DEFAULTS: Mapping[str, int] = {
    "intermediate_size": 0,
    "num_linear_layers": 0,
    "linear_key_heads": 0,
    "linear_value_heads": 0,
    "linear_key_dim": 128,
    "linear_value_dim": 128,
    "linear_conv_kernel": 4,
    "num_experts": 0,
    "top_k": 0,
    "moe_intermediate_size": 0,
    "shared_expert_intermediate_size": 0,
    "num_moe_layers": -1,
    "kv_lora_rank": 0,
    "q_lora_rank": 0,
    "qk_nope_head_dim": 0,
    "qk_rope_head_dim": 0,
    "index_topk": 0,
    "index_head_dim": 0,
    "index_n_heads": 0,
    "num_indexer_layers": 0,
    "routed_expert_hidden_size": 0,
    "weight_block_k": 0,
    "o_lora_rank": 0,
    "o_groups": 1,
    "ced_boundary": 0,
    "residual_streams": 1,
}


class _ProfileIntFields(TypedDict):
    """Typed integer geometry and schedule fields unpacked into `ModelProfile`."""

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
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_moe_layers: int
    kv_lora_rank: int
    q_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    num_indexer_layers: int
    routed_expert_hidden_size: int
    weight_block_k: int
    o_lora_rank: int
    o_groups: int
    ced_boundary: int
    residual_streams: int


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
    if hyper_connection.kind == "lowrank":
        rank = hyper_connection.lowrank_dim
        per_sublayer = (
            2 * streams * hidden_size * rank + streams * streams * hidden_size
        )
        total = num_layers * SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer
        if hyper_connection.has_final_mixer:
            total += round(2 * streams * hidden_size * rank * final_mixer_scale)
        return total
    per_sublayer = (streams * streams + MHC_DYNAMIC_PROJ_TERMS * streams) * (
        streams * hidden_size
    )
    return num_layers * SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer


def hyper_connection_total_params(profile: ModelProfile) -> int:
    """Return unsharded total hyper-connection parameter count across all layers."""
    return hyper_connection_param_count(
        profile.hyper_connection, profile.num_layers, profile.hidden_size
    )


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
        families.append("kda" if normalized_model_type in KDA_MODEL_TYPES else "gdn")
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


def _validate_dtype_fields(profile: ModelProfile) -> None:
    """Validate dtype names, activation support, and block sizes on `profile`."""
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
                msg = (
                    f"Unsupported {field_name}={dtype_val!r}: KV-only dtype is "
                    "only valid for kv_dtype"
                )
                _cfg_err(msg)
    for act_field_name, act_val in (
        ("act_dtype", profile.act_dtype),
        ("expert_act_dtype", profile.expert_act_dtype),
    ):
        if act_val and act_val.strip().lower() not in VALID_ACT_DTYPES:
            _cfg_err(
                f"Unsupported {act_field_name}={act_val!r}; "
                f"expected {sorted(VALID_ACT_DTYPES)}"
            )
    for bk_name, bk_val in (
        ("weight_block_k", profile.weight_block_k),
        ("expert_weight_block_k", profile.expert_weight_block_k),
    ):
        if bk_val is not None and bk_val < 0:
            _cfg_err(f"{bk_name} must be >= 0, got {bk_val}")


def _validate_layer_index_list(
    layer_indices: Sequence[int],
    field_name: str,
    num_layers: int,
) -> None:
    """Validate that `layer_indices` holds unique layer IDs in `[0, num_layers)`."""
    seen: set[int] = set()
    for layer_index in layer_indices:
        if not (0 <= layer_index < num_layers):
            msg = (
                f"{field_name} contains out-of-range layer index {layer_index}; "
                f"expected [0, num_layers={num_layers})"
            )
            _cfg_err(msg)
        if layer_index in seen:
            msg = f"{field_name} contains duplicate layer index {layer_index}"
            _cfg_err(msg)
        seen.add(layer_index)


def _validate_owner_list_layers(
    owners: Sequence[SparseCacheOwner],
    field_name: str,
    num_layers: int,
) -> None:
    """Validate owner layers and user lists lie uniquely in `[0, num_layers)`."""
    seen_owners: set[int] = set()
    for index, owner in enumerate(owners):
        if not (0 <= owner.layer < num_layers):
            msg = (
                f"{field_name}[{index}].layer ({owner.layer}) out of range "
                f"[0, num_layers={num_layers})"
            )
            _cfg_err(msg)
        if owner.layer in seen_owners:
            msg = f"{field_name} contains duplicate owner layer {owner.layer}"
            _cfg_err(msg)
        seen_owners.add(owner.layer)
        _validate_layer_index_list(
            owner.users,
            f"{field_name}[{index}].users",
            num_layers,
        )


def _validate_profile_layer_refs(profile: ModelProfile) -> None:
    """Validate sparse-attention and host-table layer IDs against `num_layers`."""
    num_layers = profile.num_layers
    sparse_attn = profile.sparse_attn
    if sparse_attn is not None:
        _validate_layer_index_list(
            sparse_attn.window_layers,
            f"Model {profile.name!r} sparse_attn.window_layers",
            num_layers,
        )
        _validate_owner_list_layers(
            sparse_attn.kv_owners,
            f"Model {profile.name!r} sparse_attn.kv_owners",
            num_layers,
        )
        _validate_owner_list_layers(
            sparse_attn.index_owners,
            f"Model {profile.name!r} sparse_attn.index_owners",
            num_layers,
        )
    seen_table_names: set[str] = set()
    for index, host_table in enumerate(profile.host_tables):
        if host_table.name in seen_table_names:
            _cfg_err(
                f"Model {profile.name!r} duplicate host_tables name {host_table.name!r}"
            )
        seen_table_names.add(host_table.name)
        _validate_layer_index_list(
            host_table.layers,
            f"Model {profile.name!r} host_tables[{index}].layers",
            num_layers,
        )


def _validate_profile_scalars(profile: ModelProfile) -> None:
    """Validate direct scalar bounds and enum invariants on `profile`."""
    num_layers = profile.num_layers
    if not (0 <= profile.num_linear_layers <= num_layers):
        _cfg_err(
            f"Model {profile.name!r} num_linear_layers ({profile.num_linear_layers}) "
            f"must lie in [0, num_layers={num_layers}]"
        )
    if num_layers > 0 and not (0 <= profile.ced_boundary < num_layers):
        _cfg_err(
            f"Model {profile.name!r} ced_boundary ({profile.ced_boundary}) "
            f"must lie in [0, num_layers={num_layers})"
        )
    allowed_dcp_spans = get_args(DcpSpan)
    if profile.dcp_span not in allowed_dcp_spans:
        _cfg_err(
            f"Model {profile.name!r} dcp_span must be one of "
            f"{sorted(allowed_dcp_spans)}, got {profile.dcp_span!r}"
        )
    if profile.o_groups < 1:
        _cfg_err(
            f"Model {profile.name!r} o_groups must be >= 1, got {profile.o_groups}"
        )
    if profile.o_lora_rank < 0:
        _cfg_err(
            f"Model {profile.name!r} o_lora_rank must be >= 0, "
            f"got {profile.o_lora_rank}"
        )
    if profile.weight_block_k < 0:
        _cfg_err(
            f"Model {profile.name!r} weight_block_k must be >= 0, "
            f"got {profile.weight_block_k}"
        )
    if profile.expert_weight_block_k is not None and profile.expert_weight_block_k < 0:
        _cfg_err(
            f"Model {profile.name!r} expert_weight_block_k must be >= 0, "
            f"got {profile.expert_weight_block_k}"
        )
    if (
        profile.sparse_attn is not None
        and profile.sparse_attn.kind in ("qsa", "msa")
        and profile.ced_boundary > 0
    ):
        _cfg_err(
            f"Model {profile.name!r} ced_boundary > 0 is not supported for "
            f"sparse_attn kind={profile.sparse_attn.kind!r}"
        )


def finalize_model_profile(profile: ModelProfile) -> ModelProfile:
    """Return an immutable ModelProfile with derived layer metadata populated."""
    if profile.sparse_attn is not None:
        profile = replace(
            profile,
            index_topk=0,
            index_head_dim=0,
            index_n_heads=0,
            num_indexer_layers=0,
            kv_compress_factor=1.0,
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
    num_layers = profile.num_layers
    _validate_profile_scalars(profile)
    _validate_profile_layer_refs(profile)
    if (
        profile.sparse_attn is not None
        and profile.sparse_attn.kind == "csa"
        and not (
            profile.sparse_attn.kv_owners or profile.sparse_attn.has_separate_window
        )
    ):
        _cfg_err(
            f"Model {profile.name!r} sparse_attn kind='csa' requires "
            "non-empty kv_owners or a separate sliding window"
        )
    has_exp = profile.num_experts > 0
    attn_layers = profile.num_attention_layers or (
        num_layers - profile.num_linear_layers
    )
    moe = num_layers * has_exp if profile.num_moe_layers < 0 else profile.num_moe_layers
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
        profile.is_periodic
        and not (0 < moe < num_layers)
        and not (0 < idx_layers < attn_layers)
    )
    w_dtype = profile.weight_dtype.strip().lower()
    default_act_dtype = "fp8" if w_dtype in QUANT_SUB_8BIT_WEIGHT_DTYPES else w_dtype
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
        act_dtype=(profile.act_dtype or default_act_dtype).strip().lower(),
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
    val = mapping.get(key)
    if val is None:
        return False
    if type(val) is not bool:
        _arch_err(f"{key} must be a boolean, got {val!r}")
    return val


def default_serving_state_dtype(model_type: str) -> str:
    """Return the default TPU serving recurrent cache dtype for `model_type`.

    HuggingFace checkpoints record training/reference SSM precision (such as
    `mamba_ssm_dtype: "float32"` on Qwen3.5), not the serving cache layout.
    `megakernel/core` stores GDN recurrent state in `bf16`, whereas model types
    in `FP32_RECURRENT_STATE_MODEL_TYPES` (KDA and `qwen4_exp`) use `fp32`.
    """
    normalized = model_type.strip().lower().removesuffix("_text")
    return "fp32" if normalized in FP32_RECURRENT_STATE_MODEL_TYPES else "bf16"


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
    """Return whether `flags` matches a core `SwitchSlot` repeating cycle.

    Per `SwitchSlot` in `megakernel/core/spec.py`, branches run in consecutive
    layers per cycle, so a valid period `p` dividing `len(flags)` repeats
    verbatim with at most two contiguous runs inside one cycle.
    """
    total = len(flags)
    if total == 0:
        return True
    flags_list = list(flags)
    max_runs_per_cycle = 2
    for period in range(1, total + 1):
        if total % period != 0:
            continue
        cycle = flags_list[:period]
        if cycle * (total // period) != flags_list:
            continue
        runs = 1 + sum(cycle[idx] != cycle[idx - 1] for idx in range(1, period))
        if runs <= max_runs_per_cycle:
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
        probes = (
            f"{module_prefix}.{idx}.self_attn.{projection_name}"
            for module_prefix in ATTENTION_MODULE_PREFIXES
            for projection_name in ATTENTION_PROJECTION_NAMES
        )
        if any(m(probe) is not None for probe in probes for m in matchers):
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
        weights_map = (
            as_mapping(group_map.get("weights")) if group_map is not None else None
        )
        if weights_map is None:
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
            raw_val = mapping.get(key)
            if raw_val is None:
                continue
            if type(raw_val) is not str or not raw_val.strip():
                _arch_err(f"Expected non-empty string for {key!r}, got {raw_val!r}")
            normalized = raw_val.strip().lower().removeprefix("torch.")
            canonical = HF_TORCH_DTYPES.get(normalized)
            if canonical is None:
                _arch_err(
                    f"Unsupported torch_dtype={raw_val!r}; "
                    f"expected {sorted(HF_TORCH_DTYPES)}"
                )
            if chosen is None:
                chosen = canonical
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
    if (
        not block_k
        and not dense_unquantized
        and quant_method == SUB_BYTE_QUANT_GROUP_METHOD
        and 0 < bits < BITS_FP8
        and group_size > 0
    ):
        block_k = group_size
    return block_k


def _validate_mxfp8_block_size(quant_map: Mapping[str, object]) -> None:
    """Validate `weight_block_size`/`block_size` when provided on `mxfp8` configs."""
    if "weight_block_size" not in quant_map and "block_size" not in quant_map:
        return
    raw_block_size = (
        quant_map.get("weight_block_size")
        if "weight_block_size" in quant_map
        else quant_map.get("block_size")
    )
    block_size_seq = as_sequence(raw_block_size)
    parsed_block_size = (
        tuple(as_scalar_number(entry) for entry in block_size_seq)
        if block_size_seq is not None
        else None
    )
    if parsed_block_size != (1.0, float(MXFP8_BLOCK_K)):
        _arch_err(
            f"mxfp8 requires weight_block_size=[1, {MXFP8_BLOCK_K}], "
            f"got {raw_block_size!r}"
        )


def _validate_mxfp8_moe_metadata(
    quant_map: Mapping[str, object],
    moe_quant_algo: str,
    raw_expert_dtype: str,
) -> None:
    """Validate `moe_quant_algo` and `moe_quant_format` consistency on `mxfp8`."""
    if "moe_quant_algo" in quant_map and moe_quant_algo != "nvfp4":
        _arch_err(
            f"Unsupported mxfp8 moe_quant_algo={quant_map.get('moe_quant_algo')!r}; "
            "expected 'nvfp4'"
        )
    if "moe_quant_format" not in quant_map:
        return
    raw_moe_format = quant_map.get("moe_quant_format")
    if (
        not isinstance(raw_moe_format, str)
        or raw_moe_format.strip().lower() != "nvfp4-pack-quantized"
    ):
        _arch_err(
            f"Unsupported mxfp8 moe_quant_format={raw_moe_format!r}; "
            "expected 'nvfp4-pack-quantized'"
        )
    if raw_expert_dtype != "nvfp4":
        _arch_err(
            "mxfp8 moe_quant_format='nvfp4-pack-quantized' requires nvfp4 experts, "
            f"got expert_dtype={raw_expert_dtype or '<none>'!r}"
        )


def _validate_and_resolve_mxfp8_quant(
    quant_map: Mapping[str, object],
    moe_quant_algo: str,
    raw_expert_dtype: str,
    expert_weight_block_k: int | None,
) -> int | None:
    """Validate `mxfp8` block and MoE metadata and return expert weight block-k."""
    _validate_mxfp8_block_size(quant_map)
    _validate_mxfp8_moe_metadata(quant_map, moe_quant_algo, raw_expert_dtype)
    moe_group_size = 0
    if "group_size" in quant_map:
        if raw_expert_dtype != "nvfp4":
            _arch_err(
                "mxfp8 group_size is only valid for nvfp4 experts, got "
                f"expert_dtype={raw_expert_dtype or '<none>'!r}"
            )
        moe_group_size = _hf_int_scalar(quant_map, "group_size", default=0, lo=1)
        if moe_group_size != NVFP4_BLOCK_K:
            _arch_err(
                f"mxfp8 with NVFP4 experts requires group_size={NVFP4_BLOCK_K}, "
                f"got {quant_map.get('group_size')!r}"
            )
    if raw_expert_dtype != "nvfp4":
        return expert_weight_block_k
    if expert_weight_block_k is None:
        if moe_group_size <= 0:
            _arch_err("mxfp8 with NVFP4 experts requires positive group_size")
        expert_weight_block_k = moe_group_size
    if expert_weight_block_k != NVFP4_BLOCK_K:
        _arch_err(
            "mxfp8 with NVFP4 experts requires "
            f"expert_weight_block_k={NVFP4_BLOCK_K}, got {expert_weight_block_k}"
        )
    return expert_weight_block_k


def _parse_moe_quant_algo(
    quant_map: Mapping[str, object], q_method: str, raw_expert_dtype: str
) -> str:
    """Validate and normalize `moe_quant_algo`/`moe_quant_format` against `q_method`."""
    raw_moe_quant_algo = quant_map.get("moe_quant_algo")
    if raw_moe_quant_algo is not None and not isinstance(raw_moe_quant_algo, str):
        _arch_err(
            f"moe_quant_algo must be a string, got {type(raw_moe_quant_algo).__name__}"
        )
    moe_quant_algo = (raw_moe_quant_algo or "").strip().lower()
    if q_method != "mxfp8" and "moe_quant_algo" in quant_map:
        _arch_err(
            f"moe_quant_algo={raw_moe_quant_algo!r} is only valid with "
            f"quant_method='mxfp8', got {q_method or '<none>'!r}"
        )
    if q_method != "mxfp8" and "moe_quant_format" in quant_map:
        _arch_err(
            "moe_quant_format is only valid with quant_method='mxfp8', "
            f"got {q_method or '<none>'!r}"
        )
    if raw_expert_dtype and moe_quant_algo and raw_expert_dtype != moe_quant_algo:
        _arch_err(
            f"Conflicting expert_dtype={raw_expert_dtype!r} and "
            f"moe_quant_algo={moe_quant_algo!r}"
        )
    return moe_quant_algo


def _parse_expert_weight_block_k(
    quant_map: Mapping[str, object], text_config: Mapping[str, object]
) -> int | None:
    """Parse optional non-negative `expert_weight_block_k` from HF configs."""
    for mapping in (quant_map, text_config):
        if "expert_weight_block_k" not in mapping:
            continue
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
    cfg_pair = (text_config, raw_config)
    torch_dtype, has_torch_dtype = _extract_hf_torch_dtype(cfg_pair)
    bits, group_size = _extract_compressed_tensors_weights(quant_map)
    raw_act = _first_str((quant_map, text_config, raw_config), ("act_dtype",)).lower()
    activation_scheme = str(quant_map.get("activation_scheme") or "").strip().lower()
    if not raw_act and activation_scheme == "none":
        raw_act = "bf16"
    raw_expert_dtype = _first_str(
        (quant_map, text_config, raw_config), ("expert_dtype",)
    ).lower()
    moe_quant_algo = _parse_moe_quant_algo(quant_map, q_method, raw_expert_dtype)
    if not raw_expert_dtype and moe_quant_algo == "nvfp4":
        raw_expert_dtype = "nvfp4"
    dense_unquantized = _quant_skips_attention(quant_map, num_layers, full_attn_layers)
    block_k = _resolve_weight_block_k(
        quant_map,
        text_config,
        q_method,
        (bits, group_size),
        dense_unquantized=dense_unquantized,
    )
    expert_weight_block_k = _parse_expert_weight_block_k(quant_map, text_config)
    if (
        expert_weight_block_k is None
        and dense_unquantized
        and q_method == SUB_BYTE_QUANT_GROUP_METHOD
        and 0 < bits < BITS_FP8
        and group_size > 0
    ):
        expert_weight_block_k = group_size
    scale_format = str(quant_map.get("scale_fmt") or "").strip().lower()
    eff_exp_block_k = (
        block_k if expert_weight_block_k is None else expert_weight_block_k
    )
    if (
        raw_expert_dtype == "fp4"
        and scale_format == "ue8m0"
        and eff_exp_block_k == MXFP4_BLOCK_K
    ):
        raw_expert_dtype = "mxfp4"
    if q_method == "mxfp8":
        expert_weight_block_k = _validate_and_resolve_mxfp8_quant(
            quant_map, moe_quant_algo, raw_expert_dtype, expert_weight_block_k
        )
    if dense_unquantized and block_k > 0:
        if expert_weight_block_k is None:
            expert_weight_block_k = block_k
        block_k = 0
    return _QuantFields(
        torch_dtype=torch_dtype,
        quant_method=q_method,
        raw_weight_dtype=_first_str(cfg_pair, ("weight_dtype",)).lower(),
        raw_expert_dtype=raw_expert_dtype,
        raw_activation_dtype=raw_act,
        weight_block_k=block_k,
        expert_weight_block_k=expert_weight_block_k,
        has_quant_config=bool(quant_map),
        has_explicit_torch_dtype=has_torch_dtype,
        dense_unquantized=dense_unquantized,
        activation_scheme=activation_scheme,
    )


def _infer_quant_dtypes_with_source(quant: _QuantFields) -> tuple[str, str, str]:
    """Infer `(weight_dtype, expert_dtype, dtype_source)` from quant metadata."""
    normalized_torch = quant.torch_dtype.lower()
    unquantized = (
        "fp32"
        if any(token in normalized_torch for token in ("fp32", "float32"))
        else "bf16"
    )
    if quant.quant_method in ("fp8", "mxfp8"):
        inferred = "fp8"
    elif quant.quant_method == SUB_BYTE_QUANT_GROUP_METHOD:
        inferred = "mxfp4"
    else:
        inferred = unquantized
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
    raw_sched = text_config.get("indexer_types")
    if raw_sched is None:
        raw_sched = text_config.get("index_topk_pattern")
    if raw_sched is not None:
        seq = as_sequence(raw_sched)
        if seq is None or len(seq) != num_layers:
            _arch_err(
                f"Indexer schedule length must equal num_hidden_layers ({num_layers})"
            )
        full = sum(
            1
            for i, entry in enumerate(seq)
            if _classify_indexer_schedule_entry(entry, i)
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
    topk = _int_field(cfg, ("index_topk",))
    hdim = _int_field(cfg, ("index_head_dim",))
    nheads = _int_field(cfg, ("index_n_heads", "index_num_heads"))
    return (
        topk,
        hdim,
        nheads,
        _resolve_indexer_layers(cfg, num_layers, attn_layers, (topk, hdim, nheads)),
    )


def _extract_moe_dims(
    text_config: Mapping[str, object], num_layers: int, hidden_size: int
) -> tuple[int, int, int, int, int, int]:
    """Return MoE layer and hidden-dimension tuple from `text_config`."""
    num_experts = _int_field(
        text_config, ("num_experts", "n_routed_experts", "num_local_experts")
    )
    raw_mlp_only = text_config.get("mlp_only_layers")
    if raw_mlp_only is not None and as_sequence(raw_mlp_only) is None:
        _arch_err("mlp_only_layers must be a sequence")
    mlp_only = _validated_layer_indices(raw_mlp_only, "mlp_only_layers", num_layers)
    raw_moe_layer_freq = text_config.get("moe_layer_freq")
    use_freq_sequence = raw_moe_layer_freq is not None and not (
        type(raw_moe_layer_freq) is int and raw_moe_layer_freq == 1
    )
    if use_freq_sequence:
        moe_layer_freq_seq = as_sequence(raw_moe_layer_freq)
        if moe_layer_freq_seq is None:
            _arch_err(
                f"moe_layer_freq must be 1 or a sequence, got {raw_moe_layer_freq!r}"
            )
        if num_layers > 0 and len(moe_layer_freq_seq) != num_layers:
            _arch_err(
                f"moe_layer_freq length ({len(moe_layer_freq_seq)}) != "
                f"num_hidden_layers ({num_layers})"
            )
        moe_layer_count = 0
        for entry in moe_layer_freq_seq:
            if type(entry) is bool or (type(entry) is int and entry >= 0):
                moe_layer_count += 1 if entry else 0
            else:
                _arch_err(
                    "moe_layer_freq entries must be booleans or non-negative "
                    f"integers, got {entry!r}"
                )
        dense_prefix_layers = max(0, num_layers - moe_layer_count)
    elif text_config.get("first_k_dense_replace") is not None:
        dense_prefix_layers = _int_field(text_config, ("first_k_dense_replace",))
    elif mlp_only is not None:
        dense_prefix_layers = len(mlp_only)
    else:
        dense_prefix_layers = 0
    if num_layers > 0 and dense_prefix_layers > num_layers:
        _arch_err(
            f"first_k_dense_replace ({dense_prefix_layers}) > "
            f"num_hidden_layers ({num_layers})"
        )
    moe_layers = max(0, num_layers - dense_prefix_layers) * (num_experts > 0)
    default_ffn_size = (
        0 if (num_layers > 0 and moe_layers == num_layers) else 4 * hidden_size
    )
    raw_intermediate_size = _int_field(
        text_config, ("intermediate_size",), default=default_ffn_size
    )
    moe_inter = _int_field(
        text_config,
        ("moe_intermediate_size", "latent_moe_dim"),
        default=raw_intermediate_size * (num_experts > 0),
    )
    intermediate_size = _int_field(
        text_config, ("dense_intermediate_size",), default=raw_intermediate_size
    )
    n_shared = _int_field(text_config, ("n_shared_experts", "num_shared_experts"))
    shared_inter = _int_field(
        text_config,
        ("shared_expert_intermediate_size", "shared_intermediate_size"),
        default=n_shared * moe_inter,
    )
    top_k = _int_field(
        text_config, ("num_experts_per_tok", "num_experts_per_token")
    ) * (num_experts > 0)
    return num_experts, top_k, intermediate_size, moe_inter, shared_inter, moe_layers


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
        return _checked_int(raw_value, label, lo=lo)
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
    owner_spec: tuple[int, int, int, float | None],
) -> tuple[SparseCacheOwner, ...]:
    """Construct CSA2 KV or index owner descriptors across consumer layer ranges."""
    record_elems, candidate_source_layer, candidate_scan_cap, elem_bytes = owner_spec
    validated_sources = _validated_layer_indices(sources, field_name, num_layers)
    if validated_sources is None:
        return ()
    sorted_source_layers = sorted(validated_sources)
    owners: list[SparseCacheOwner] = []
    for position, source_layer in enumerate(sorted_source_layers):
        stop = (
            sorted_source_layers[position + 1]
            if position + 1 < len(sorted_source_layers)
            else num_layers
        )
        users = tuple(
            layer_idx
            for layer_idx in range(source_layer, stop)
            if not ratios or (layer_idx < len(ratios) and ratios[layer_idx] > 0)
        )
        ratio = (
            float(ratios[source_layer])
            if source_layer < len(ratios) and ratios[source_layer] > 0
            else 1.0
        )
        max_scan_records = (
            candidate_scan_cap
            if (candidate_scan_cap > 0 and source_layer > candidate_source_layer)
            else None
        )
        owners.append(
            SparseCacheOwner(
                layer=source_layer,
                record_tokens=ratio,
                record_elems=record_elems,
                elem_bytes=elem_bytes,
                record_overhead_bytes=float(WORD_ALIGN_BYTES),
                replication="per_rank",
                users=users,
                max_scan_records=max_scan_records,
            )
        )
    return tuple(owners)


def _parse_hf_qsa(
    text_config: Mapping[str, object], index_budget: int
) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Query-Selected Sparse Attention (QSA) from HF `text_config`."""
    ratio = _hf_int_scalar(text_config, "indexer_compress_ratio", default=4, lo=1)
    try:
        spec = SparseAttnSpec(
            kind="qsa",
            window_tokens=0,
            # QSA rounds indexer_budget up to the next compressed-block boundary
            # minus the current token (e.g., (2048 // 4 + 1) * 4 - 1 = 2051),
            # unlike MSA's topk_blocks * block_size.
            select_tokens=(index_budget // ratio + 1) * ratio - 1,
            index_heads=_hf_int_scalar(text_config, "indexer_n_heads", default=4, lo=1),
            index_kv_heads=_hf_int_scalar(
                text_config, "indexer_kv_heads", default=1, lo=1
            ),
            index_dim=_hf_int_scalar(
                text_config, "indexer_head_dim", default=128, lo=1
            ),
            index_compress_ratio=ratio,
        )
    except errors.MegakernelConfigError as exc:
        msg = str(exc)
        raise UnsupportedArchitectureError(msg) from exc
    return spec, "kv_heads", 0


def _validated_csa_compress_ratios(
    raw_ratios: object, num_layers: int
) -> tuple[int, ...]:
    """Validate optional CSA compress ratios (`>= 0`, length `>= num_layers`)."""
    ratios = _hf_int_tuple(raw_ratios, "compress_ratios")
    for ratio_value in ratios:
        if ratio_value < 0:
            _arch_err(
                f"compress_ratios entries must be non-negative, got {ratio_value}"
            )
    if ratios and len(ratios) < num_layers:
        _arch_err(
            f"compress_ratios length ({len(ratios)}) must be >= "
            f"num_hidden_layers ({num_layers})"
        )
    return ratios[:num_layers]


def _parse_hf_csa(
    text_config: Mapping[str, object],
    attention_geometry: tuple[int, int, int, int],
    kv_sources: Sequence[int],
    *,
    model_type: str = "",
) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Compressed Sparse Attention v2 (CSA2) with Sliding Window Attention (SWA).

    Extracts CSA2 and SWA geometry plus Chunked Encoder-Decoder (CED) boundary
    from the HF `text_config` mapping.
    """
    num_layers, num_kv_heads, head_dim, o_lora_rank = attention_geometry
    index_source_layers = _hf_int_tuple(
        text_config.get("index_source_layer_ids"), "index_source_layer_ids"
    )
    ratios = _validated_csa_compress_ratios(
        text_config.get("compress_ratios"), num_layers
    )
    shared_mqa = num_kv_heads == 1 and o_lora_rank > 0
    kv_record_elements = (1 if shared_mqa else 2) * max(1, num_kv_heads) * head_dim
    index_head_dim = _hf_int_scalar(text_config, "index_head_dim", default=128, lo=1)
    candidate_source_layer = _hf_int_scalar(
        text_config, "candidate_source_layer_id", default=0, lo=0
    )
    if num_layers > 0 and candidate_source_layer >= num_layers:
        _arch_err(
            f"candidate_source_layer_id ({candidate_source_layer}) must lie in "
            f"[0, num_layers={num_layers})"
        )
    candidate_topk_blocks = _hf_int_scalar(
        text_config, "candidate_topk_blocks", default=0, lo=0
    )
    candidate_block_size = _hf_int_scalar(
        text_config, "candidate_block_size", default=0, lo=0
    )
    candidate_scan_cap = candidate_topk_blocks * candidate_block_size
    kv_owners = _build_csa_owners(
        kv_sources,
        "kv_source_layer_ids",
        ratios,
        num_layers,
        (kv_record_elements, 0, 0, None),
    )
    if ratios and any(not owner.users for owner in kv_owners):
        _arch_err(
            "compress_ratios assigns zero active user layers to a "
            "kv_source_layer_ids owner"
        )
    index_owners = _build_csa_owners(
        index_source_layers,
        "index_source_layer_ids",
        ratios,
        num_layers,
        (index_head_dim, candidate_source_layer, candidate_scan_cap, 1.0),
    )
    sliding_window_tokens = _hf_int_scalar(
        text_config, "sliding_window", default=0, lo=0
    )
    window_bytes_per_token = (
        float(kv_record_elements * BF16_BYTES) if sliding_window_tokens > 0 else 0.0
    )
    ring_bytes_per_request = (
        sum(
            ceil(owner.record_tokens)
            for owner in kv_owners
            if owner.record_tokens > 1.0
        )
        * kv_record_elements
        * FP32_BYTES
    )
    resolved_model_type = (
        (model_type or str(text_config.get("model_type") or ""))
        .strip()
        .lower()
        .removesuffix("_text")
    )
    default_ced_boundary = (
        num_layers // 2
        if num_layers > 0 and resolved_model_type in CED_HALF_DEPTH_MODEL_TYPES
        else 0
    )
    ced_boundary_layer = _hf_int_scalar(
        text_config, "ced_boundary", default=default_ced_boundary, lo=0
    )
    if num_layers > 0 and ced_boundary_layer >= num_layers:
        _arch_err(
            f"ced_boundary ({ced_boundary_layer}) must lie in "
            f"[0, num_layers={num_layers})"
        )
    try:
        spec = SparseAttnSpec(
            kind="csa",
            window_tokens=sliding_window_tokens,
            window_bytes_per_token=window_bytes_per_token,
            window_layers=tuple(range(num_layers)) if sliding_window_tokens > 0 else (),
            select_tokens=_hf_int_scalar(text_config, "index_topk", default=0, lo=0),
            index_heads=_hf_int_scalar(text_config, "index_n_heads", default=0, lo=0),
            index_dim=index_head_dim,
            kv_owners=kv_owners,
            index_owners=index_owners,
            shared_kv_mqa=shared_mqa,
            kv_owner_ring_bytes_per_req=ring_bytes_per_request,
        )
    except errors.MegakernelConfigError as exc:
        msg = str(exc)
        raise UnsupportedArchitectureError(msg) from exc
    return spec, "kv_heads", ced_boundary_layer


def _msa_nonneg_int(sparse_map: Mapping[str, object], key: str, default: int) -> int:
    """Return present non-None MSA integer field (>= 0), or `default`."""
    return _hf_int_scalar(
        sparse_map,
        key,
        default=default,
        lo=0,
        field_name=f"sparse_attention_config.{key}",
    )


def _validate_hf_msa_freq_and_options(
    sparse_attn_config: Mapping[str, object], *, use_sparse: bool
) -> None:
    """Validate optional HF `sparse_attention_config` frequency and score keys."""
    if (raw_freq := sparse_attn_config.get("sparse_attention_freq")) is not None:
        freq = _hf_int_tuple(raw_freq, "sparse_attention_config.sparse_attention_freq")
        if not freq or any(entry < 0 for entry in freq):
            _arch_err(
                "sparse_attention_config.sparse_attention_freq must be "
                "non-empty non-negative integers"
            )
        if use_sparse and sum(freq) == 0:
            _arch_err(
                "sparse_attention_config.sparse_attention_freq cannot be "
                "all zero when use_sparse_attention is True"
            )
    if (
        raw_disable := sparse_attn_config.get("sparse_disable_index_value")
    ) is not None and not isinstance(raw_disable, bool):
        disable_flags = _hf_int_tuple(
            raw_disable, "sparse_attention_config.sparse_disable_index_value"
        )
        if not disable_flags or any(flag not in (0, 1) for flag in disable_flags):
            _arch_err(
                "sparse_attention_config.sparse_disable_index_value must be a "
                "boolean or non-empty sequence of 0/1 integers"
            )
    if (raw_score := sparse_attn_config.get("sparse_score_type")) is not None:
        score_type = scalar_str(raw_score, "sparse_attention_config.sparse_score_type")
        if not score_type.strip():
            _arch_err("sparse_attention_config.sparse_score_type must be non-empty")


def _validate_hf_msa_mapping(
    raw_sparse_config: object,
) -> tuple[bool, Mapping[str, object] | None]:
    """Validate optional HF `sparse_attention_config` and return `(enabled, map)`."""
    if raw_sparse_config is None:
        return False, None
    sparse_attn_config = as_mapping(raw_sparse_config)
    if sparse_attn_config is None:
        _arch_err(
            "sparse_attention_config must be a mapping, "
            f"got {type(raw_sparse_config).__name__}"
        )
    try:
        reject_unknown_keys(
            sparse_attn_config,
            HF_SPARSE_ATTENTION_CONFIG_KEYS,
            "sparse_attention_config",
        )
        raw_use_sparse = sparse_attn_config.get("use_sparse_attention")
        if raw_use_sparse is None:
            _arch_err("sparse_attention_config missing required 'use_sparse_attention'")
        use_sparse = scalar_bool(
            raw_use_sparse, "sparse_attention_config.use_sparse_attention"
        )
        _validate_hf_msa_freq_and_options(sparse_attn_config, use_sparse=use_sparse)
    except errors.MegakernelConfigError as exc:
        msg = str(exc)
        raise UnsupportedArchitectureError(msg) from exc
    return use_sparse, sparse_attn_config


def _parse_hf_msa(
    sparse_map: Mapping[str, object],
) -> tuple[SparseAttnSpec, DcpSpan, int]:
    """Parse Multi-Scale Sparse Attention (MSA) from HF `sparse_attention_config`."""
    block_size = _hf_int_scalar(
        sparse_map,
        "sparse_block_size",
        default=128,
        lo=1,
        field_name="sparse_attention_config.sparse_block_size",
    )
    forced_blocks = _msa_nonneg_int(
        sparse_map, "sparse_init_block", 0
    ) + _msa_nonneg_int(sparse_map, "sparse_local_block", 1)
    topk_blocks = max(
        forced_blocks, _msa_nonneg_int(sparse_map, "sparse_topk_blocks", 16)
    )
    index_heads = _msa_nonneg_int(sparse_map, "sparse_num_index_heads", 4)
    index_dim = _msa_nonneg_int(sparse_map, "sparse_index_dim", 128)
    spec = SparseAttnSpec(
        kind="msa",
        window_tokens=0,
        select_tokens=topk_blocks * block_size,
        index_heads=index_heads,
        index_dim=index_dim,
    )
    return spec, "tp_group", 0


def _parse_hf_sparse_attn(
    text_config: Mapping[str, object],
    attention_geometry: tuple[int, int, int, int],
    *,
    model_type: str = "",
) -> tuple[SparseAttnSpec | None, DcpSpan, int]:
    """Parse sparse attention geometry (QSA, CSA2+SWA, or MSA) from HF config."""
    num_layers = attention_geometry[0]
    index_budget_tokens = _hf_int_scalar(text_config, "indexer_budget", default=0, lo=0)
    kv_source_layers = _hf_int_tuple(
        text_config.get("kv_source_layer_ids"), "kv_source_layer_ids"
    )
    use_msa, sparse_attn_config = _validate_hf_msa_mapping(
        text_config.get("sparse_attention_config")
    )
    has_qsa = index_budget_tokens > 0
    has_csa = bool(kv_source_layers)
    if sum((has_qsa, has_csa, use_msa)) > 1:
        _arch_err(
            "Conflicting sparse attention specs: configure at most one of "
            "QSA ('indexer_budget'), CSA ('kv_source_layer_ids'), or "
            "MSA ('sparse_attention_config')"
        )
    if has_csa:
        return _parse_hf_csa(
            text_config,
            attention_geometry,
            kv_source_layers,
            model_type=model_type,
        )
    ced_boundary_val = _hf_int_scalar(text_config, "ced_boundary", default=0, lo=0)
    if num_layers > 0 and ced_boundary_val >= num_layers:
        _arch_err(
            f"ced_boundary ({ced_boundary_val}) must lie in "
            f"[0, num_layers={num_layers})"
        )
    if has_qsa:
        if ced_boundary_val > 0:
            _arch_err(
                "ced_boundary > 0 is not supported for sparse attention kind 'qsa'"
            )
        return _parse_hf_qsa(text_config, index_budget_tokens)
    if use_msa and sparse_attn_config is not None:
        if ced_boundary_val > 0:
            _arch_err(
                "ced_boundary > 0 is not supported for sparse attention kind 'msa'"
            )
        return _parse_hf_msa(sparse_attn_config)
    return None, "kv_heads", ced_boundary_val


def _parse_hf_hyper_connection(
    text_config: Mapping[str, object],
) -> HyperConnectionSpec | None:
    """Parse low-rank HyperConnection or Sinkhorn mHC spec from HF `text_config`."""
    _reject_none_hc_fields(text_config)
    has_hc_count = "hc_count" in text_config
    has_hc_lowrank = "hc_lowrank" in text_config
    has_hc_mult = "hc_mult" in text_config
    has_hc_sinkhorn = "hc_sinkhorn_iters" in text_config
    hc_stream_count = _hf_int_scalar(text_config, "hc_count", default=1, lo=1)
    hc_lowrank_dim = _hf_int_scalar(text_config, "hc_lowrank", default=0, lo=0)
    mhc_stream_count = _hf_int_scalar(text_config, "hc_mult", default=1, lo=1)
    sinkhorn_iters = _hf_int_scalar(text_config, "hc_sinkhorn_iters", default=0, lo=0)
    lowrank_active = hc_stream_count > 1 or hc_lowrank_dim > 0
    mhc_active = mhc_stream_count > 1 or sinkhorn_iters > 0
    if (lowrank_active and (has_hc_mult or has_hc_sinkhorn)) or (
        mhc_active and (has_hc_count or has_hc_lowrank)
    ):
        _arch_err(
            "Conflicting HyperConnection ('hc_count'/'hc_lowrank') and "
            "mHC ('hc_mult'/'hc_sinkhorn_iters') config fields"
        )
    if (hc_stream_count > 1 and not has_hc_lowrank) or (
        hc_lowrank_dim > 0 and hc_stream_count <= 1
    ):
        _arch_err(
            "Partial lowrank HyperConnection config requires "
            "hc_count > 1 and hc_lowrank"
        )
    if (mhc_stream_count > 1 and not has_hc_sinkhorn) or (
        sinkhorn_iters > 0 and mhc_stream_count <= 1
    ):
        _arch_err("Partial mHC config requires hc_mult > 1 and hc_sinkhorn_iters")
    if hc_stream_count > 1 and hc_lowrank_dim > 0:
        return HyperConnectionSpec(
            kind="lowrank",
            num_streams=hc_stream_count,
            lowrank_dim=hc_lowrank_dim,
            has_final_mixer=True,
        )
    if mhc_stream_count > 1 and sinkhorn_iters > 0:
        return HyperConnectionSpec(
            kind="mhc",
            num_streams=mhc_stream_count,
            sinkhorn_iters=sinkhorn_iters,
        )
    return None


def _is_prime(value: int) -> bool:
    """Return True when integer `value` is prime."""
    first_prime = 2
    first_odd_prime = 3
    if value < first_prime:
        return False
    if value == first_prime:
        return True
    if value % first_prime == 0:
        return False
    return all(
        value % divisor
        for divisor in range(first_odd_prime, math.isqrt(value) + 1, first_prime)
    )


def compute_ple_table_bytes(
    text_config: Mapping[str, object], ple_layer_count: int, ple_dim: int
) -> int:
    """Derive total Per-Layer Embedding (PLE) table bytes from n-gram config."""
    if ple_layer_count <= 0 or ple_dim <= 0:
        return 0
    base = _hf_int_scalar(text_config, "ngram_vocab_size_base", default=0, lo=0)
    ngram_size = _hf_int_scalar(text_config, "ngram_size", default=3, lo=2)
    heads_per_ngram = _hf_int_scalar(text_config, "heads_per_ngram", default=8, lo=1)
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if ple_dim % ngram_heads != 0:
        _arch_err(
            f"ple_embed_dim ({ple_dim}) must be divisible by "
            f"ngram_heads ({ngram_heads})"
        )
    if base <= 0:
        return 0
    divisor = _hf_int_scalar(
        text_config, "make_ngram_vocab_size_divisible_by", default=128, lo=1
    )
    shard_dim = ple_dim // ngram_heads
    total_rows = 0
    prime = base - 1
    for _ in range(ple_layer_count):
        layer_sum = 0
        for _ in range(ngram_heads):
            prime += 1
            while not _is_prime(prime):
                prime += 1
            layer_sum += prime
        total_rows += ceil(layer_sum / divisor) * divisor
    return total_rows * shard_dim


def _model_dtype_elem_bytes(model_dtype: str) -> int:
    """Return integer element byte width for an HF config model dtype string."""
    normalized = canonical_kv_dtype(model_dtype.strip().lower().removeprefix("torch."))
    elem_bytes = DTYPE_BYTES.get(normalized)
    if elem_bytes is None or elem_bytes < 1.0 or not float(elem_bytes).is_integer():
        _arch_err(f"Unsupported HF model dtype for PLE state: {model_dtype!r}")
    return int(elem_bytes)


def _parse_hf_ple_table(
    text_config: Mapping[str, object],
    num_layers: int,
    hidden_size: int,
    *,
    model_dtype: str = "bf16",
) -> HostTableBreakSpec | None:
    """Parse optional 1-based Per-Layer Embedding (PLE) table spec from HF config."""
    ple_layer_ids = _hf_int_tuple(text_config.get("ple_layer_ids"), "ple_layer_ids")
    validated_ple_layers = _validated_layer_indices(
        ple_layer_ids, "ple_layer_ids", num_layers, base=1
    )
    if validated_ple_layers is None:
        return None
    ple_layer_indices = tuple(sorted(layer_id - 1 for layer_id in validated_ple_layers))
    ple_embed_dim = _hf_int_scalar(
        text_config, "ple_embed_dim", default=hidden_size, lo=1
    )
    ple_conv_kernel_size = _hf_int_scalar(
        text_config, "ple_conv_kernel_size", default=4, lo=1
    )
    # transformers.Qwen4ExpTextConfig defaults ngram_size to 3 and
    # ple_conv_kernel_size to 4; vllm_torchtpu.models.qwen4_exp.ple defines
    # conv_state_len = (ple_conv_kernel_size - 1) * ngram_size and
    # qwen4_exp/model.py sets window_shape = (conv_state_len, hidden_size * hc_count)
    # in the config model dtype plus (ngram_size - 1) int32 context token IDs.
    ngram_size = _hf_int_scalar(text_config, "ngram_size", default=3, lo=2)
    streams = _hf_int_scalar(text_config, "hc_count", default=1, lo=1)
    ple_layer_count = len(ple_layer_indices)
    model_dtype_bytes = _model_dtype_elem_bytes(model_dtype)
    conv_state_len = (ple_conv_kernel_size - 1) * ngram_size
    conv_window_bytes = conv_state_len * hidden_size * streams * model_dtype_bytes
    ngram_context_bytes = (ngram_size - 1) * INT32_BYTES
    state_bytes_per_request = ple_layer_count * (
        conv_window_bytes + ngram_context_bytes
    )
    ple_dense_projection_params = (
        ple_layer_count * (streams + 1) * hidden_size * ple_embed_dim
    )
    return HostTableBreakSpec(
        name="ple",
        layers=ple_layer_indices,
        table_bytes_total=compute_ple_table_bytes(
            text_config, ple_layer_count, ple_embed_dim
        ),
        h2d_bytes_per_token=float(ple_layer_count * ple_embed_dim),
        hbm_resident=True,
        shard_axis="tp",
        state_bytes_per_request=state_bytes_per_request,
        dense_proj_params=ple_dense_projection_params,
        replicated_projection=True,
    )


def _parse_hf_engram_tables(
    text_config: Mapping[str, object], num_layers: int, hidden_size: int
) -> tuple[HostTableBreakSpec, ...]:
    """Parse optional 0-based Engram embedding table specs from HF config."""
    engram_layer_ids = _hf_int_tuple(
        text_config.get("engram_layer_ids"), "engram_layer_ids"
    )
    validated_engram_layers = _validated_layer_indices(
        engram_layer_ids, "engram_layer_ids", num_layers
    )
    if validated_engram_layers is None:
        return ()
    engram_row_counts = _hf_int_tuple(
        text_config.get("engram_num_embeddings"), "engram_num_embeddings"
    )
    if len(engram_row_counts) != len(validated_engram_layers):
        _arch_err(
            "engram_num_embeddings length "
            f"({len(engram_row_counts)}) must match engram_layer_ids length "
            f"({len(validated_engram_layers)})"
        )
    for row_count in engram_row_counts:
        if row_count < 0:
            _arch_err(
                f"engram_num_embeddings entries must be non-negative, got {row_count}"
            )
    orders = _hf_int_scalar(text_config, "engram_max_ngram_size", default=4, lo=2) - 1
    engram_num_heads = _hf_int_scalar(text_config, "engram_n_heads", default=8, lo=1)
    engram_head_dim = _hf_int_scalar(text_config, "engram_head_dim", default=256, lo=1)
    mhc_stream_count = _hf_int_scalar(text_config, "hc_mult", default=1, lo=1)
    engram_dense_projection_params = (
        orders
        * engram_num_heads
        * engram_head_dim
        * (mhc_stream_count + 1)
        * hidden_size
    )
    engram_row_bytes = engram_head_dim + ceil(engram_head_dim / ENGRAM_SCALE_BLOCK_SIZE)
    h2d_bytes_per_token = float(orders * engram_num_heads * engram_row_bytes)
    return tuple(
        HostTableBreakSpec(
            name=f"engram_l{layer_idx}",
            layers=(layer_idx,),
            table_bytes_total=engram_row_counts[index] * engram_row_bytes,
            h2d_bytes_per_token=h2d_bytes_per_token,
            hbm_resident=False,
            shard_axis="dp_local",
            dense_proj_params=engram_dense_projection_params,
        )
        for index, layer_idx in enumerate(validated_engram_layers)
    )


def _parse_hf_host_tables(
    text_config: Mapping[str, object],
    num_layers: int,
    hidden_size: int,
    *,
    model_dtype: str = "bf16",
) -> tuple[HostTableBreakSpec, ...]:
    """Parse PLE and Engram embedding lookup tables from HF `text_config`."""
    tables: list[HostTableBreakSpec] = []
    if (
        ple_table := _parse_hf_ple_table(
            text_config, num_layers, hidden_size, model_dtype=model_dtype
        )
    ) is not None:
        tables.append(ple_table)
    tables.extend(_parse_hf_engram_tables(text_config, num_layers, hidden_size))
    return tuple(tables)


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
    checks = (
        (
            profile.num_linear_layers > profile.num_layers,
            f"num_linear_layers ({profile.num_linear_layers}) > "
            f"num_hidden_layers ({profile.num_layers})",
        ),
        (
            not (0 <= profile.num_moe_layers <= profile.num_layers),
            f"num_moe_layers ({profile.num_moe_layers}) must lie in "
            f"[0, num_hidden_layers={profile.num_layers}]",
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


def parse_hf_config_profile(
    raw_config: Mapping[str, object], *, name: str = "model"
) -> ModelProfile:
    """Parse a HuggingFace config mapping without enforcing preset identity."""
    text_config = _extract_text_subconfig(raw_config)
    model_type = _first_str((text_config, raw_config), ("model_type",)).lower()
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
    (
        num_experts,
        top_k,
        intermediate_size,
        moe_inter,
        shared_intermediate_size,
        moe_layers,
    ) = _extract_moe_dims(text_config, num_layers, hidden_size)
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
        text_config, num_layers, hidden_size, model_dtype=quant.torch_dtype
    )
    idx_topk, index_head_dim, idx_nheads, idx_layers = (
        (0, 0, 0, 0)
        if sparse_attn is not None
        else _resolve_dsa_fields(text_config, num_layers, attn_layers)
    )
    w_dtype, exp_dtype, dtype_src = _infer_quant_dtypes_with_source(quant)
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
    output_gate_text = str(text_config.get("output_gate_type") or "").strip().lower()
    has_attn_gate = (
        attn_gate
        or mla_gate
        or has_attention_output_gate
        or output_gate_text
        not in (
            "",
            "none",
            "null",
            "false",
        )
    )
    resolved_expert_act_dtype = (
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
        intermediate_size=intermediate_size,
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
        num_experts=num_experts,
        top_k=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_intermediate_size,
        num_moe_layers=moe_layers,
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
        expert_weight_block_k=quant.expert_weight_block_k,
        # Apply TPU serving cache policy rather than HF mamba_ssm_dtype.
        state_dtype=default_serving_state_dtype(model_type),
        model_type=model_type,
        has_attn_output_gate=has_attn_gate,
        dtype_source=dtype_src,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        ced_boundary=ced_boundary,
        dcp_span=dcp_span,
        expert_act_dtype=resolved_expert_act_dtype,
        sparse_attn=sparse_attn,
        hyper_connection=hyper_connection,
        host_tables=host_tables,
    )
    _validate_hf_profile(profile, raw_layer_types)
    return finalize_model_profile(profile)


def _parse_preset_owner(
    raw_entry: Mapping[str, object], *, field_name: str = "owner"
) -> SparseCacheOwner:
    """Parse one `SparseCacheOwner` entry from `models.json`."""
    reject_unknown_keys(raw_entry, PRESET_SPARSE_OWNER_KEYS, field_name)
    if "layer" not in raw_entry:
        msg = f"{field_name} missing required 'layer'"
        _cfg_err(msg)
    raw_elem_bytes = raw_entry.get("elem_bytes")
    raw_max_scan_records = raw_entry.get("max_scan_records")
    return SparseCacheOwner(
        layer=scalar_int(raw_entry["layer"], f"{field_name}.layer"),
        record_tokens=scalar_float(
            raw_entry.get("record_tokens", 1.0), f"{field_name}.record_tokens"
        ),
        record_elems=scalar_int(
            raw_entry.get("record_elems", 0), f"{field_name}.record_elems"
        ),
        elem_bytes=(
            scalar_float(raw_elem_bytes, f"{field_name}.elem_bytes")
            if raw_elem_bytes is not None
            else None
        ),
        record_overhead_bytes=scalar_float(
            raw_entry.get("record_overhead_bytes", 0.0),
            f"{field_name}.record_overhead_bytes",
        ),
        replication=cast(
            "SparseCacheReplication",
            scalar_str(
                raw_entry.get("replication", "per_rank"), f"{field_name}.replication"
            ).strip(),
        ),
        users=int_tuple(raw_entry.get("users"), f"{field_name}.users"),
        max_scan_records=(
            scalar_int(raw_max_scan_records, f"{field_name}.max_scan_records")
            if raw_max_scan_records is not None
            else None
        ),
    )


def _parse_preset_owner_list(
    raw_entries: object, field_name: str
) -> tuple[SparseCacheOwner, ...]:
    """Parse an optional sequence of `SparseCacheOwner` mappings from JSON."""
    if raw_entries is None:
        return ()
    seq = as_sequence(raw_entries)
    if seq is None:
        msg = f"{field_name} must be a sequence, got {type(raw_entries).__name__}"
        _cfg_err(msg)
    owners: list[SparseCacheOwner] = []
    for index, item in enumerate(seq):
        owner_map = as_mapping(item)
        if owner_map is None:
            msg = f"{field_name}[{index}] must be a mapping, got {type(item).__name__}"
            _cfg_err(msg)
        owners.append(
            _parse_preset_owner(owner_map, field_name=f"{field_name}[{index}]")
        )
    return tuple(owners)


def _parse_preset_sparse_attn(raw_entry: object) -> SparseAttnSpec | None:
    """Parse optional `SparseAttnSpec` dictionary from `models.json`."""
    if raw_entry is None:
        return None
    mapping = as_mapping(raw_entry)
    if mapping is None:
        msg = f"sparse_attn must be a mapping, got {type(raw_entry).__name__}"
        _cfg_err(msg)
    if "kind" not in mapping:
        msg = "sparse_attn missing required 'kind'"
        _cfg_err(msg)
    reject_unknown_keys(mapping, PRESET_SPARSE_ATTN_KEYS, "sparse_attn")
    kv_owners = _parse_preset_owner_list(
        mapping.get("kv_owners"), "sparse_attn.kv_owners"
    )
    index_owners = _parse_preset_owner_list(
        mapping.get("index_owners"), "sparse_attn.index_owners"
    )
    return SparseAttnSpec(
        kind=cast("SparseAttnKind", scalar_str(mapping["kind"], "sparse_attn.kind")),
        window_tokens=scalar_int(
            mapping.get("window_tokens", 0), "sparse_attn.window_tokens"
        ),
        window_bytes_per_token=scalar_float(
            mapping.get("window_bytes_per_token", 0.0),
            "sparse_attn.window_bytes_per_token",
        ),
        window_layers=int_tuple(
            mapping.get("window_layers"), "sparse_attn.window_layers"
        ),
        select_tokens=scalar_int(
            mapping.get("select_tokens", 0), "sparse_attn.select_tokens"
        ),
        index_heads=scalar_int(
            mapping.get("index_heads", 0), "sparse_attn.index_heads"
        ),
        index_kv_heads=scalar_int(
            mapping.get("index_kv_heads", 1), "sparse_attn.index_kv_heads"
        ),
        index_dim=scalar_int(mapping.get("index_dim", 0), "sparse_attn.index_dim"),
        index_compress_ratio=scalar_int(
            mapping.get("index_compress_ratio", 1),
            "sparse_attn.index_compress_ratio",
        ),
        kv_owners=kv_owners,
        index_owners=index_owners,
        shared_kv_mqa=scalar_bool(
            mapping.get("shared_kv_mqa", False), "sparse_attn.shared_kv_mqa"
        ),
        kv_owner_ring_bytes_per_req=scalar_int(
            mapping.get("kv_owner_ring_bytes_per_req", 0),
            "sparse_attn.kv_owner_ring_bytes_per_req",
        ),
    )


def parse_preset_hyper_connection(raw_entry: object) -> HyperConnectionSpec | None:
    """Parse optional `HyperConnectionSpec` dictionary from `models.json`."""
    if raw_entry is None:
        return None
    mapping = as_mapping(raw_entry)
    if mapping is None:
        msg = f"hyper_connection must be a mapping, got {type(raw_entry).__name__}"
        _cfg_err(msg)
    if "kind" not in mapping:
        msg = "hyper_connection missing required 'kind'"
        _cfg_err(msg)
    reject_unknown_keys(mapping, PRESET_HYPER_CONNECTION_KEYS, "hyper_connection")
    return HyperConnectionSpec(
        kind=cast(
            "HyperConnectionKind",
            scalar_str(mapping["kind"], "hyper_connection.kind"),
        ),
        num_streams=scalar_int(
            mapping.get("num_streams", 4), "hyper_connection.num_streams"
        ),
        lowrank_dim=scalar_int(
            mapping.get("lowrank_dim", 0), "hyper_connection.lowrank_dim"
        ),
        sinkhorn_iters=scalar_int(
            mapping.get("sinkhorn_iters", 0), "hyper_connection.sinkhorn_iters"
        ),
        has_final_mixer=scalar_bool(
            mapping.get("has_final_mixer", False), "hyper_connection.has_final_mixer"
        ),
    )


def _parse_one_preset_host_table(index: int, item: object) -> HostTableBreakSpec:
    """Parse and validate one `HostTableBreakSpec` entry from `models.json`."""
    prefix = f"host_tables[{index}]"
    table_mapping = as_mapping(item)
    if table_mapping is None:
        msg = f"{prefix} must be a mapping, got {type(item).__name__}"
        _cfg_err(msg)
    reject_unknown_keys(table_mapping, PRESET_HOST_TABLE_KEYS, prefix)
    for required_key in ("name", "table_bytes_total"):
        if required_key not in table_mapping:
            msg = f"{prefix} missing required {required_key!r}"
            _cfg_err(msg)
    return HostTableBreakSpec(
        name=scalar_str(table_mapping["name"], f"{prefix}.name"),
        layers=int_tuple(table_mapping.get("layers"), f"{prefix}.layers"),
        table_bytes_total=scalar_int(
            table_mapping["table_bytes_total"], f"{prefix}.table_bytes_total"
        ),
        h2d_bytes_per_token=scalar_float(
            table_mapping.get("h2d_bytes_per_token", 0.0),
            f"{prefix}.h2d_bytes_per_token",
        ),
        hbm_resident=scalar_bool(
            table_mapping.get("hbm_resident", False), f"{prefix}.hbm_resident"
        ),
        shard_axis=cast(
            "HostTableShardAxis",
            scalar_str(table_mapping.get("shard_axis", "tp"), f"{prefix}.shard_axis"),
        ),
        state_bytes_per_request=scalar_int(
            table_mapping.get("state_bytes_per_request", 0),
            f"{prefix}.state_bytes_per_request",
        ),
        dense_proj_params=scalar_int(
            table_mapping.get("dense_proj_params", 0),
            f"{prefix}.dense_proj_params",
        ),
        replicated_projection=scalar_bool(
            table_mapping.get("replicated_projection", False),
            f"{prefix}.replicated_projection",
        ),
    )


def _parse_preset_host_tables(raw_entry: object) -> tuple[HostTableBreakSpec, ...]:
    """Parse optional `HostTableBreakSpec` entries from `models.json`."""
    if raw_entry is None:
        return ()
    seq = as_sequence(raw_entry)
    if seq is None:
        msg = f"host_tables must be a sequence, got {type(raw_entry).__name__}"
        _cfg_err(msg)
    return tuple(
        _parse_one_preset_host_table(index, item) for index, item in enumerate(seq)
    )


def _preset_to_model_profile(slug: str, entry: Mapping[str, object]) -> ModelProfile:
    """Construct and validate a ModelProfile from one `models.json` preset entry."""
    ints: dict[str, int] = {}
    for key in PRESET_REQUIRED_INT_KEYS:
        if key not in entry:
            _cfg_err(f"Preset {slug!r} missing required geometry key {key!r}")
        ints[key] = scalar_int(entry[key], f"{slug}.{key}")
    for key, default in PRESET_OPTIONAL_INT_DEFAULTS.items():
        ints[key] = scalar_int(entry.get(key, default), f"{slug}.{key}")
    raw_expert_block = entry.get("expert_weight_block_k")
    expert_block_k = (
        _checked_int(raw_expert_block, f"{slug}.expert_weight_block_k", lo=0)
        if raw_expert_block is not None
        else None
    )
    model_type = str(entry.get("model_type", ""))
    default_state_dtype = default_serving_state_dtype(model_type)
    dcp_span_value = (
        scalar_str(entry.get("dcp_span", "kv_heads"), f"{slug}.dcp_span")
        .strip()
        .lower()
    )
    allowed_dcp_spans = get_args(DcpSpan)
    if dcp_span_value not in allowed_dcp_spans:
        _cfg_err(
            f"Preset {slug!r} dcp_span must be one of {list(allowed_dcp_spans)}, "
            f"got {dcp_span_value!r}"
        )
    profile = finalize_model_profile(
        ModelProfile(
            name=slug,
            **cast("_ProfileIntFields", ints),
            weight_dtype=str(entry.get("weight_dtype", "fp8")).lower(),
            expert_dtype=str(entry.get("expert_dtype", "")).lower(),
            act_dtype=str(entry.get("act_dtype", "")).lower(),
            expert_act_dtype=str(entry.get("expert_act_dtype", "")).lower(),
            kv_dtype=str(entry.get("kv_dtype", "fp8")).lower(),
            state_dtype=str(entry.get("state_dtype", default_state_dtype)).lower(),
            model_type=model_type,
            has_attn_output_gate=scalar_bool(
                entry.get("has_attn_output_gate", False),
                f"{slug}.has_attn_output_gate",
            ),
            kv_compress_factor=scalar_float(
                entry.get("kv_compress_factor", 1.0), f"{slug}.kv_compress_factor"
            ),
            layer_families=tuple(
                str(item) for item in (as_sequence(entry.get("layer_families")) or ())
            ),
            dtype_source=f"preset ({slug})",
            expert_weight_block_k=expert_block_k,
            dcp_span=cast("DcpSpan", dcp_span_value),
            sparse_attn=_parse_preset_sparse_attn(entry.get("sparse_attn")),
            hyper_connection=parse_preset_hyper_connection(
                entry.get("hyper_connection")
            ),
            host_tables=_parse_preset_host_tables(entry.get("host_tables")),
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
    return presets, aliases, sources, dtype_basis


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
    missing_override_dtypes = sorted(
        SUPPORTED_EXPERT_OVERRIDE_DTYPES - set(CANONICAL_WEIGHT_BLOCK_K)
    )
    msg = (
        "CANONICAL_WEIGHT_BLOCK_K missing supported expert override "
        f"dtypes: {missing_override_dtypes}"
    )
    raise RuntimeError(msg)
CANONICAL_EXPERT_BLOCK_K_BY_DTYPE: Mapping[str, int] = {
    dtype_name: CANONICAL_WEIGHT_BLOCK_K[dtype_name]
    for dtype_name in sorted(SUPPORTED_EXPERT_OVERRIDE_DTYPES)
}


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
            _checked_int(getattr(self, name), f"ParallelLayout.{name}", lo=1)
        _checked_int(self.spec_tokens, "ParallelLayout.spec_tokens", lo=0)
        for idx, count in enumerate(self.layer_groups):
            _checked_int(count, f"ParallelLayout.layer_groups[{idx}]", lo=1)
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
        return self.host_table_hbm_overrides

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
    axes = ("tp", "ep", "dp", "pp", "dcp", "pcp")
    raw_execution_mode = raw.get("execution", "full")
    normalized_execution_mode = (
        scalar_str(raw_execution_mode, "execution").strip().lower()
    )
    if normalized_execution_mode not in VALID_EXECUTION_MODES:
        valid = sorted(VALID_EXECUTION_MODES)
        _cfg_err(f"execution must be one of {valid}, got {raw_execution_mode!r}")
    raw_overrides = raw.get("host_table_hbm_overrides")
    overrides = (
        parse_host_table_hbm_overrides(raw_overrides)
        if raw_overrides is not None
        else ()
    )
    return ParallelLayout(
        spec_tokens=scalar_int(raw.get("spec_tokens", 0), "spec_tokens"),
        layer_groups=int_tuple(raw.get("layer_groups"), "layer_groups"),
        execution=cast("ExecutionMode", normalized_execution_mode),
        host_table_hbm_overrides=overrides,
        **{k: scalar_int(raw.get(k, 1), k) for k in axes},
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
    return deployments


DEPLOYMENT_PRESETS = load_deployment_presets()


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
    pairs: tuple[tuple[str, str | None], ...] = (
        ("weight_dtype", overrides.get("weight_dtype")),
        ("expert_dtype", overrides.get("expert_dtype")),
        ("act_dtype", overrides.get("act_dtype")),
        ("expert_act_dtype", overrides.get("expert_act_dtype")),
        ("kv_dtype", overrides.get("kv_dtype")),
        ("state_dtype", overrides.get("state_dtype")),
    )
    normalized: dict[str, str] = {}
    for field_name, raw_val in pairs:
        if raw_val is None:
            continue
        cleaned = raw_val.strip().lower()
        normalized[field_name] = (
            cleaned
            if field_name != "kv_dtype" or cleaned in DTYPE_BYTES
            else canonical_kv_dtype(cleaned)
        )
    for field_name, allowed_dtypes in (
        ("weight_dtype", SUPPORTED_WEIGHT_OVERRIDE_DTYPES),
        ("expert_dtype", SUPPORTED_EXPERT_OVERRIDE_DTYPES),
    ):
        if (
            dtype_val := normalized.get(field_name)
        ) is not None and dtype_val not in allowed_dtypes:
            _arch_err(
                f"Unsupported {field_name}={dtype_val!r}; "
                f"supported: {sorted(allowed_dtypes)}"
            )
    for act_field_name in ("act_dtype", "expert_act_dtype"):
        if (act_val := normalized.get(act_field_name)) is not None and (
            act_val not in VALID_ACT_DTYPES
        ):
            _cfg_err(
                f"Unsupported {act_field_name}={act_val!r}; "
                f"expected {sorted(VALID_ACT_DTYPES)}"
            )
    return {k: _require_known_dtype(v, k) for k, v in normalized.items()}


def resolve_precision(
    model_profile: ModelProfile, overrides: DtypeOverrides
) -> ModelProfile:
    """Resolve precision overrides with isolated block sizes and field provenance."""
    normalized = _validated_precision_overrides(overrides)
    if not normalized:
        return model_profile
    cur_weight = model_profile.weight_dtype.strip().lower()
    cur_expert = (model_profile.expert_dtype or cur_weight).strip().lower()
    cur_act = model_profile.act_dtype.strip().lower()
    cur_expert_act = model_profile.expert_act_dtype.strip().lower()
    resolved_weight = normalized.get("weight_dtype", cur_weight)
    weight_changed = resolved_weight != cur_weight
    distinct_exp = bool(model_profile.expert_dtype and cur_expert != cur_weight)
    expert_override = normalized.get("expert_dtype")
    if expert_override is not None:
        resolved_expert = expert_override
    elif weight_changed and not distinct_exp:
        resolved_expert = resolved_weight
    else:
        resolved_expert = cur_expert
    expert_changed = resolved_expert != cur_expert
    resolved_act = normalized.get("act_dtype", cur_act)
    act_changed = resolved_act != cur_act
    if (expert_act_override := normalized.get("expert_act_dtype")) is not None:
        resolved_expert_act = expert_act_override
    elif act_changed or resolved_expert not in QUANT_SUB_8BIT_WEIGHT_DTYPES:
        resolved_expert_act = ""
    else:
        resolved_expert_act = cur_expert_act
    prev_fields = {
        "weight_dtype": cur_weight,
        "expert_dtype": cur_expert,
        "act_dtype": cur_act,
        "expert_act_dtype": cur_expert_act,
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
    if (
        expert_override is not None or (weight_changed and not distinct_exp)
    ) and expert_changed:
        if resolved_expert not in CANONICAL_EXPERT_BLOCK_K_BY_DTYPE:
            _arch_err(
                f"Unsupported expert_dtype={resolved_expert!r}: missing canonical "
                f"block_k entry (known: {sorted(CANONICAL_EXPERT_BLOCK_K_BY_DTYPE)})"
            )
        resolved_expert_block_k: int | None = CANONICAL_EXPERT_BLOCK_K_BY_DTYPE[
            resolved_expert
        ]
    else:
        resolved_expert_block_k = model_profile.expert_weight_block_k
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
        dtype_source=f"flag ({', '.join(changed_fields)})",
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
        parsed: object = json.loads(config_path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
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
