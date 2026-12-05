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
"""Megakernel advisor data schemas, JSON helpers, and workload specifications."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, TypedDict, cast, get_args

from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles

from .constants import (
    CALIBRATION_DIR,
    CHIP_ALIASES,
    COLLECTIVE_PATH_XLA,
    CORE_LIMITS,
    CORE_MODULE_FAMILIES,
    CORE_SUPPORTED_DTYPES,
    DECODER_COVERAGE_STATEMENT,
    DEFAULT_PHASE,
    DTYPE_BYTES,
    EFFICIENCY_BRACKETS,
    HBM_UTILIZATION_CAP,
    MEASUREMENTS_SCHEMA,
    MIN_COLLECTIVE_GROUP_SIZE,
    MIN_VMEM_MIB,
    PUBLIC_MEASUREMENT_ALIASES,
    STRUCTURAL_LAYER_TAGS,
    SUPPORTED_ONCHIP_FAMILIES,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    VALID_COLLECTIVE_PATHS,
    VALID_DMA_BUFFERS,
    DcpSpan,
    ExecutionMode,
    FusionScope,
    GainBasis,
    HostTableShardAxis,
    HyperConnectionKind,
    SparseAttnKind,
    SparseCacheReplication,
)

if TYPE_CHECKING:
    from .chips import ChipSpec
    from .models import ModelProfile, ParallelLayout

Phase = Literal["decode", "verify", "prefill", "mixed"]
MoEMode = Literal["masked_on_chip", "grouped_on_chip", "grouped_in_hbm", "dense_mlp"]
ProvenanceTag = Literal["DERIVED", "ASSUMED", "MEASURED"]
ObjectiveMode = Literal["step", "throughput", "both"]
DispatchRegime = Literal["auto", "zero_floor", "compiled_xla", "unfused_eager"]
SupportStatus = Literal["baseline", "within_core_limits", "outside_core_limits"]
StepUnit = Literal["", "per_stage", "e2e"]
StepFloorKind = Literal["single", "pipeline", "microbatch"]
ScopeUiStatus = Literal["ok", "infeasible", "invalid_config", "overflow"]
VALID_SOURCE_SCOPES: frozenset[str] = frozenset(
    {"", "megakernel", *get_args(FusionScope)}
)
VALID_STEP_UNITS: frozenset[str] = frozenset(get_args(StepUnit))
VALID_SCOPE_UI_STATUSES: frozenset[str] = frozenset(get_args(ScopeUiStatus))
BUCKET_SCHEDULE_SCHEMA = "advisor.bucket_schedule.v1"
BUCKET_CONSUMER_STATUS = "advisory_offline_v1"
MEASUREMENTS_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "source",
        "launch_gap_us",
        "collectives",
        "step_coverage",
        "step_time_us",
        "per_op_step_us",
        "host_head_us",
        "dcn_bw_gbps",
        "ring_plan",
    }
)
MEASUREMENTS_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "file",
        "image",
        "scope",
        "chip",
        "model",
        "phase",
        "batch",
        "tp",
        "ep",
        "dp",
        "pp",
        "dcp",
        "pcp",
        "step_unit",
        "desc",
        "provenance",
    }
)
MEASUREMENTS_QUANTILE_KEYS: frozenset[str] = frozenset(
    {"p50", "p90", "n", "step_idle_gap_us", "num_layers_norm", "unit"}
)
MEASUREMENTS_HOST_HEAD_KEYS: frozenset[str] = frozenset({"p50", "p90", "n"})
MEASUREMENTS_STEP_TIME_KEYS: frozenset[str] = frozenset({"p50", "p90", "n"})
MEASUREMENTS_STEP_COVERAGE_KEYS: frozenset[str] = frozenset(
    {"fused_eligible_fraction", "basis", "n"}
)
MEASUREMENTS_RING_PLAN_KEYS: frozenset[str] = frozenset(
    {
        "dense_slots",
        "expert_slots",
        "dense_slot_bytes",
        "expert_slot_bytes",
        "compiler_spill_reserve_bytes",
    }
)
ALLOWED_RING_PLAN_KEYS: frozenset[str] = MEASUREMENTS_RING_PLAN_KEYS
ALLOWED_EFFICIENCY_KEYS: frozenset[str] = frozenset(
    {"eta_hbm", "eta_dense", "eta_moe_grouped", "eta_ici"}
)
MEASUREMENTS_COLLECTIVE_KEYS: frozenset[str] = frozenset(
    {"path", "op", "group_size", "latency_us", "mean_latency_us", "n", "bytes"}
)

__all__ = [
    "ALLOWED_EFFICIENCY_KEYS",
    "ALLOWED_RING_PLAN_KEYS",
    "ALLOWED_WORKLOAD_MAPPING_KEYS",
    "BUCKET_CONSUMER_STATUS",
    "BUCKET_SCHEDULE_SCHEMA",
    "CORE_MODULE_FAMILIES",
    "CORE_SUPPORTED_DTYPES",
    "DTYPE_BYTES",
    "STRUCTURAL_LAYER_TAGS",
    "SUPPORTED_ONCHIP_FAMILIES",
    "VALID_SCOPE_UI_STATUSES",
    "VALID_SOURCE_SCOPES",
    "VALID_STEP_UNITS",
    "AdvisorReport",
    "AdvisorSweepReport",
    "BucketScheduleEntry",
    "BucketScheduleReport",
    "CollectiveCall",
    "DcpSpan",
    "DisaggHandoffSpec",
    "DispatchRegime",
    "EfficiencySpec",
    "ExecutionMode",
    "FusionScope",
    "GainBasis",
    "HostTableBreakSpec",
    "HostTableShardAxis",
    "HyperConnectionKind",
    "HyperConnectionSpec",
    "LayerGroupCandidate",
    "LayerGroupSearchReport",
    "MeasurementsData",
    "MoEMode",
    "ObjectiveMode",
    "ParallelismComparisonRow",
    "ParallelismRecommendation",
    "Phase",
    "ProvenanceMetric",
    "ProvenanceTag",
    "RegimeEntry",
    "RingPlan",
    "ScopeEstimate",
    "ScopeUiStatus",
    "SparseAttnKind",
    "SparseAttnSpec",
    "SparseCacheOwner",
    "SparseCacheReplication",
    "StepFloorKind",
    "SupportStatus",
    "WorkloadSpec",
    "align_batch_to_dp",
    "as_mapping",
    "as_scalar_number",
    "as_sequence",
    "default_double_buffer_ring_plan",
    "format_measurements_source",
    "format_parallel_layout_label",
    "int_tuple",
    "load_measurements",
    "load_strict_json",
    "measurements_for_phase",
    "measurements_for_workload",
    "opt_bool_field",
    "opt_enum_field",
    "opt_float_field",
    "opt_int_field",
    "opt_nullable_float_field",
    "optional_mapping",
    "parse_host_table_hbm_overrides",
    "public_calibration_path",
    "reject_unknown_keys",
    "scalar_bool",
    "scalar_float",
    "scalar_int",
    "scope_ui_status",
    "scalar_str",
    "validate_table_overrides_tuple",
    "workload_spec_from_mapping",
    "workload_spec_from_serialized",
]


def _reject_nonfinite_json_constant(constant: str) -> object:
    """Reject non-standard JSON float constants such as `NaN` and `Infinity`."""
    msg = f"Non-finite JSON constant is not allowed: {constant!r}"
    raise ValueError(msg)


def load_strict_json(raw_text: str) -> object:
    """Parse JSON strictly, rejecting `NaN`, `Infinity`, and `-Infinity`."""
    return json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)


PAIR_LENGTH = 2


def parse_host_table_hbm_overrides(
    raw_overrides: object, label: str = "host_table_hbm_overrides"
) -> tuple[tuple[str, bool], ...]:
    """Parse and validate `(table_name, hbm_resident)` override entries."""
    if raw_overrides is None:
        return ()
    mapping = as_mapping(raw_overrides)
    if mapping is not None:
        pairs: list[tuple[str, bool]] = []
        seen_names: set[str] = set()
        for table_name, raw_resident_flag in mapping.items():
            if type(table_name) is not str or not table_name.strip():
                msg = f"{label} keys must be non-empty strings, got {table_name!r}"
                raise errors.MegakernelConfigError(msg)
            cleaned_name = table_name.strip()
            if cleaned_name in seen_names:
                msg = f"Duplicate host table override for {cleaned_name!r} in {label}"
                raise errors.MegakernelConfigError(msg)
            seen_names.add(cleaned_name)
            pairs.append(
                (
                    cleaned_name,
                    scalar_bool(raw_resident_flag, f"{label}[{table_name!r}]"),
                )
            )
        return tuple(pairs)
    entry_sequence = as_sequence(raw_overrides)
    if entry_sequence is not None:
        pairs = []
        seen_names: set[str] = set()
        for index, item in enumerate(entry_sequence):
            pair = as_sequence(item)
            if pair is None or len(pair) != PAIR_LENGTH:
                msg = f"{label}[{index}] must be a (name, bool) pair, got {item!r}"
                raise errors.MegakernelConfigError(msg)
            raw_name, raw_flag = pair[0], pair[1]
            if type(raw_name) is not str or not raw_name.strip():
                msg = (
                    f"{label}[{index}][0] must be a non-empty string, got {raw_name!r}"
                )
                raise errors.MegakernelConfigError(msg)
            table_name = raw_name.strip()
            if table_name in seen_names:
                msg = f"Duplicate host table override for {table_name!r} in {label}"
                raise errors.MegakernelConfigError(msg)
            seen_names.add(table_name)
            pairs.append((table_name, scalar_bool(raw_flag, f"{label}[{index}][1]")))
        return tuple(pairs)
    msg = f"{label} must be a mapping or sequence of (name, bool) pairs"
    raise errors.MegakernelConfigError(msg)


@dataclass(frozen=True)
class SparseCacheOwner:
    """Shared or per-layer sparse KV or indexer cache owner geometry."""

    layer: int
    record_tokens: float = 1.0
    record_elems: int = 0
    elem_bytes: float | None = None
    record_overhead_bytes: float = 0.0
    replication: SparseCacheReplication = "per_rank"
    users: tuple[int, ...] = ()
    max_scan_records: int | None = None

    def __post_init__(self) -> None:
        """Validate owner geometry, element byte sizes, and replication mode."""
        _checked_int(self.layer, "SparseCacheOwner.layer", lo=0)
        _checked_float(
            self.record_tokens,
            "SparseCacheOwner.record_tokens",
            lo=0.0,
            strict_lo=True,
        )
        _checked_int(self.record_elems, "SparseCacheOwner.record_elems", lo=0)
        if self.elem_bytes is not None:
            _checked_float(
                self.elem_bytes,
                "SparseCacheOwner.elem_bytes",
                lo=0.0,
                strict_lo=True,
            )
        _checked_float(
            self.record_overhead_bytes,
            "SparseCacheOwner.record_overhead_bytes",
            lo=0.0,
        )
        allowed_replications = get_args(SparseCacheReplication)
        if (
            type(self.replication) is not str
            or self.replication not in allowed_replications
        ):
            msg = (
                "SparseCacheOwner.replication must be one of "
                f"{list(allowed_replications)}, got {self.replication!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_nonneg_int_tuple(self.users, "SparseCacheOwner.users")
        if self.max_scan_records is not None:
            _checked_int(
                self.max_scan_records, "SparseCacheOwner.max_scan_records", lo=1
            )


@dataclass(frozen=True)
class SparseAttnSpec:
    """Unified sparse-attention specification across QSA, CSA, and MSA.

    Covers Query-Selected Sparse Attention (`qsa`), Compressed Sparse
    Attention (`csa`), and Multi-Scale Sparse Attention (`msa`).
    """

    kind: SparseAttnKind
    window_tokens: int = 0
    window_bytes_per_token: float = 0.0
    window_layers: tuple[int, ...] = ()
    select_tokens: int = 0
    index_heads: int = 0
    index_kv_heads: int = 1
    index_dim: int = 0
    index_compress_ratio: int = 1
    kv_owners: tuple[SparseCacheOwner, ...] = ()
    index_owners: tuple[SparseCacheOwner, ...] = ()
    # Multi-Query Attention (MQA): single shared KV projection/cache tensor.
    shared_kv_mqa: bool = False
    kv_owner_ring_bytes_per_req: int = 0

    def __post_init__(self) -> None:
        """Validate sparse attention kind, window, indexer geometry, and owners."""
        allowed_kinds = get_args(SparseAttnKind)
        if type(self.kind) is not str or self.kind not in allowed_kinds:
            msg = (
                f"SparseAttnSpec.kind must be one of {list(allowed_kinds)}, "
                f"got {self.kind!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_int(self.window_tokens, "SparseAttnSpec.window_tokens", lo=0)
        _checked_float(
            self.window_bytes_per_token, "SparseAttnSpec.window_bytes_per_token", lo=0.0
        )
        _checked_nonneg_int_tuple(self.window_layers, "SparseAttnSpec.window_layers")
        _checked_int(self.select_tokens, "SparseAttnSpec.select_tokens", lo=0)
        _checked_int(self.index_heads, "SparseAttnSpec.index_heads", lo=0)
        _checked_int(self.index_kv_heads, "SparseAttnSpec.index_kv_heads", lo=1)
        if self.index_heads > 0 and (
            self.index_kv_heads > self.index_heads
            or self.index_heads % self.index_kv_heads != 0
        ):
            msg = (
                f"SparseAttnSpec.index_kv_heads ({self.index_kv_heads}) must be "
                f"<= index_heads ({self.index_heads}) and divide it evenly"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_int(self.index_dim, "SparseAttnSpec.index_dim", lo=0)
        _checked_int(
            self.index_compress_ratio, "SparseAttnSpec.index_compress_ratio", lo=1
        )
        scalar_bool(self.shared_kv_mqa, "SparseAttnSpec.shared_kv_mqa")
        _checked_int(
            self.kv_owner_ring_bytes_per_req,
            "SparseAttnSpec.kv_owner_ring_bytes_per_req",
            lo=0,
        )
        if type(self.kv_owners) is not tuple or any(
            type(owner) is not SparseCacheOwner for owner in self.kv_owners
        ):
            msg = "SparseAttnSpec.kv_owners must be a tuple of SparseCacheOwner"
            raise errors.MegakernelConfigError(msg)
        if type(self.index_owners) is not tuple or any(
            type(owner) is not SparseCacheOwner for owner in self.index_owners
        ):
            msg = "SparseAttnSpec.index_owners must be a tuple of SparseCacheOwner"
            raise errors.MegakernelConfigError(msg)
        if (
            self.kind == "csa"
            and not self.kv_owners
            and not self.has_separate_window
            and not self.index_owners
        ):
            msg = (
                "SparseAttnSpec(kind='csa') requires non-empty kv_owners or "
                "a separate sliding window"
            )
            raise errors.MegakernelConfigError(msg)

    @property
    def has_separate_window(self) -> bool:
        """Return whether the sliding window is stored and priced separately."""
        return self.window_tokens > 0 and self.window_bytes_per_token > 0


@dataclass(frozen=True)
class HyperConnectionSpec:
    """Multi-stream residual hyper-connection specification.

    Covers low-rank projections (`lowrank`) and Sinkhorn
    Manifold-Constrained Hyper-Connections (`mhc`).
    """

    kind: HyperConnectionKind
    num_streams: int = 4
    lowrank_dim: int = 0
    sinkhorn_iters: int = 0
    has_final_mixer: bool = False

    def __post_init__(self) -> None:
        """Validate hyper-connection kind, stream count, and Sinkhorn parameters."""
        allowed_kinds = get_args(HyperConnectionKind)
        if type(self.kind) is not str or self.kind not in allowed_kinds:
            msg = (
                "HyperConnectionSpec.kind must be one of "
                f"{list(allowed_kinds)}, got {self.kind!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_int(self.num_streams, "HyperConnectionSpec.num_streams", lo=1)
        _checked_int(self.lowrank_dim, "HyperConnectionSpec.lowrank_dim", lo=0)
        _checked_int(self.sinkhorn_iters, "HyperConnectionSpec.sinkhorn_iters", lo=0)
        if self.kind == "lowrank" and self.lowrank_dim <= 0:
            msg = (
                "HyperConnectionSpec.lowrank_dim must be >= 1 for kind='lowrank', "
                f"got {self.lowrank_dim}"
            )
            raise errors.MegakernelConfigError(msg)
        if self.kind == "mhc" and self.sinkhorn_iters <= 0:
            msg = (
                "HyperConnectionSpec.sinkhorn_iters must be >= 1 for kind='mhc', "
                f"got {self.sinkhorn_iters}"
            )
            raise errors.MegakernelConfigError(msg)
        scalar_bool(self.has_final_mixer, "HyperConnectionSpec.has_final_mixer")


@dataclass(frozen=True)
class HostTableBreakSpec:
    """Large host-offloaded or HBM-resident embedding lookup table specification."""

    name: str
    layers: tuple[int, ...]
    table_bytes_total: int
    h2d_bytes_per_token: float
    hbm_resident: bool = False
    shard_axis: HostTableShardAxis = "tp"
    state_bytes_per_request: int = 0
    dense_proj_params: int = 0
    replicated_projection: bool = False

    def __post_init__(self) -> None:
        """Validate host-table name, layer indices, byte counts, and shard axis."""
        if type(self.name) is not str or not self.name.strip():
            msg = f"HostTableBreakSpec.name must be non-empty, got {self.name!r}"
            raise errors.MegakernelConfigError(msg)
        if self.name != self.name.strip():
            msg = (
                "HostTableBreakSpec.name must not contain surrounding whitespace, "
                f"got {self.name!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_nonneg_int_tuple(self.layers, "HostTableBreakSpec.layers")
        _checked_int(
            self.table_bytes_total, "HostTableBreakSpec.table_bytes_total", lo=0
        )
        _checked_float(
            self.h2d_bytes_per_token, "HostTableBreakSpec.h2d_bytes_per_token", lo=0.0
        )
        scalar_bool(self.hbm_resident, "HostTableBreakSpec.hbm_resident")
        allowed_axes = get_args(HostTableShardAxis)
        if type(self.shard_axis) is not str or self.shard_axis not in allowed_axes:
            msg = (
                "HostTableBreakSpec.shard_axis must be one of "
                f"{list(allowed_axes)}, got {self.shard_axis!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_int(
            self.state_bytes_per_request,
            "HostTableBreakSpec.state_bytes_per_request",
            lo=0,
        )
        _checked_int(
            self.dense_proj_params, "HostTableBreakSpec.dense_proj_params", lo=0
        )
        scalar_bool(
            self.replicated_projection, "HostTableBreakSpec.replicated_projection"
        )


def as_mapping(val: object) -> Mapping[str, object] | None:
    """Return `val` when it is a `Mapping`, else `None`."""
    return val if isinstance(val, Mapping) else None


def as_sequence(val: object) -> tuple[object, ...] | None:
    """Return `val` as a tuple when it is a `list` or `tuple`, else `None`."""
    return tuple(val) if isinstance(val, (list, tuple)) else None


def as_scalar_number(val: object) -> float | None:
    """Return finite float for numeric scalars while rejecting bools and strings."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        num = float(val)
        return num if math.isfinite(num) else None
    return None


def scalar_float(val: object, field_name: str) -> float:
    """Parse a finite JSON int/float scalar, rejecting bools and non-numbers."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        msg = f"{field_name} must be numeric, got {type(val).__name__}"
        raise errors.MegakernelConfigError(msg)
    num = float(val)
    if not math.isfinite(num):
        msg = f"{field_name} must be finite, got {val!r}"
        raise errors.MegakernelConfigError(msg)
    return num


def scalar_int(val: object, field_name: str) -> int:
    """Parse an integer scalar cleanly, rejecting bools and non-integers."""
    if isinstance(val, bool) or not isinstance(val, int):
        msg = f"{field_name} must be an integer, got {type(val).__name__}"
        raise errors.MegakernelConfigError(msg)
    return val


def scalar_bool(val: object, field_name: str) -> bool:
    """Require a strict boolean scalar."""
    if type(val) is not bool:
        msg = f"{field_name} must be a boolean, got {type(val).__name__}"
        raise errors.MegakernelConfigError(msg)
    return val


def scalar_str(val: object, field_name: str) -> str:
    """Require an exact string scalar."""
    if type(val) is not str:
        msg = f"{field_name} must be a string, got {type(val).__name__}"
        raise errors.MegakernelConfigError(msg)
    return val


def optional_mapping(raw: object, field_name: str) -> Mapping[str, object]:
    """Return a Mapping or empty dict when None; reject invalid types."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return raw
    msg = f"{field_name} must be a mapping, got {type(raw).__name__}"
    raise errors.MegakernelConfigError(msg)


def int_tuple(raw: object, field_name: str) -> tuple[int, ...]:
    """Parse an integer tuple from a JSON sequence, rejecting invalid items."""
    if raw is None:
        return ()
    seq = as_sequence(raw)
    if seq is None:
        msg = f"{field_name} must be a sequence of integers"
        raise errors.MegakernelConfigError(msg)
    return tuple(scalar_int(item, f"{field_name} entries") for item in seq)


def _checked_float(
    val: object,
    field_name: str,
    *,
    lo: float = 0.0,
    hi: float | None = None,
    strict_lo: bool = False,
) -> float:
    """Parse finite float and validate optional lower/upper bounds."""
    num = scalar_float(val, field_name)
    if (num <= lo if strict_lo else num < lo) or (hi is not None and num > hi):
        op = "(" if strict_lo else "["
        bound = (
            f"{op}{lo:g}, {hi:g}]"
            if hi is not None
            else f"{'>' if strict_lo else '>='} {lo:g}"
        )
        msg = f"{field_name} must be in {bound}, got {num}"
        raise errors.MegakernelConfigError(msg)
    return num


def _opt_float(
    val: object, field_name: str, *, strict_lo: bool = False
) -> float | None:
    """Parse an optional non-negative or strictly positive finite float."""
    return None if val is None else _checked_float(val, field_name, strict_lo=strict_lo)


def _checked_int(val: object, field_name: str, *, lo: int = 0) -> int:
    """Parse integer scalar and enforce `>= lo`."""
    num = scalar_int(val, field_name)
    if num < lo:
        msg = f"{field_name} must be >= {lo}, got {num}"
        raise errors.MegakernelConfigError(msg)
    return num


def _normalize_chip_name(chip_name: str, *, strip_megacore: bool = False) -> str:
    """Normalize chip name aliases and `tpu_` prefix, keeping megacore if asked."""
    raw = chip_name.strip().lower().removeprefix("tpu_")
    if strip_megacore:
        raw = raw.removesuffix("_megacore")
        return CHIP_ALIASES.get(raw, raw)
    if raw.endswith("_megacore"):
        base = raw.removesuffix("_megacore")
        return f"{CHIP_ALIASES.get(base, base)}_megacore"
    return CHIP_ALIASES.get(raw, raw)


def _checked_nonneg_int_tuple(val: object, field_name: str) -> tuple[int, ...]:
    """Validate that `val` is a strict tuple of non-negative integers."""
    if type(val) is not tuple:
        msg = f"{field_name} must be a tuple of non-negative ints, got {val!r}"
        raise errors.MegakernelConfigError(msg)
    for index, item in enumerate(val):
        _checked_int(item, f"{field_name}[{index}]", lo=0)
    return val


def public_calibration_path(
    chip_name: str = "tpu7x", *, calibration_dir: Path | None = None
) -> Path | None:
    """Return path to bundled architectural priors JSON for `chip_name` if present."""
    base_dir = CALIBRATION_DIR if calibration_dir is None else calibration_dir
    norm_chip = _normalize_chip_name(chip_name, strip_megacore=True)
    candidate = base_dir / f"{norm_chip}_public.json"
    return candidate if candidate.is_file() else None


class ProvenanceMetric(TypedDict):
    """Single output metric value paired with its provenance tag, source, and band."""

    value: float | int | bool | str
    unit: str
    tag: ProvenanceTag
    source: str
    band: list[float]


@dataclass(frozen=True)
class RingPlan:
    """On-chip VMEM ring-buffer slot counts and bank widths for weight streaming."""

    dense_slots: int = 2
    expert_slots: int = 2
    dense_slot_bytes: int = CORE_LIMITS.dense_slot_bytes
    expert_slot_bytes: int = CORE_LIMITS.expert_slot_bytes
    compiler_spill_reserve_bytes: int = 0

    def __post_init__(self) -> None:
        """Validate positive VMEM ring slot counts and byte widths."""
        for name, lo in (
            ("dense_slots", 1),
            ("expert_slots", 0),
            ("dense_slot_bytes", 1),
            ("expert_slot_bytes", 0),
            ("compiler_spill_reserve_bytes", 0),
        ):
            _checked_int(getattr(self, name), f"RingPlan.{name}", lo=lo)


def default_double_buffer_ring_plan(dma_buffers: int = 2) -> RingPlan:
    """Return the default n-slot weight-streaming RingPlan."""
    return RingPlan(dense_slots=dma_buffers, expert_slots=dma_buffers)


@dataclass(frozen=True)
class CollectiveCall:
    """One measured collective: where it ran, which op, across how many ranks."""

    path: str  # "xla" (an XLA op) or "in_kernel" (inside a fused call)
    op: str
    group_size: int
    latency_us: float
    n: int
    mean_latency_us: float | None = None
    bytes: int | None = None


@dataclass(frozen=True)
class MeasurementsData:
    """Calibrated runtime measurements loaded from an `advisor.measurements.v1` file."""

    source_desc: str
    source_kind: str = "trace"
    source_image: str = ""
    source_scope: str = ""
    source_chip: str = ""
    source_model: str = ""
    source_phase: str = ""
    source_batch: int | None = None
    source_tp: int | None = None
    source_ep: int | None = None
    source_dp: int | None = None
    source_pp: int = 1
    source_dcp: int | None = None
    source_pcp: int | None = None
    step_unit: StepUnit = ""
    launch_gap_p50_us: float | None = None
    launch_gap_p90_us: float | None = None
    launch_gap_n: int = 0
    collective_calls: tuple[CollectiveCall, ...] = ()
    step_coverage: float | None = None
    step_time_us: float | None = None
    per_op_step_us: float | None = None
    host_head_p50_us: float | None = None
    host_head_p90_us: float | None = None
    host_head_n: int = 0
    dcn_bw_gbps: float | None = None
    ring_plan: RingPlan | None = None
    workload_scope_flags: tuple[str, ...] = ()


def format_measurements_source(measurements: MeasurementsData | None) -> str:
    """Return a concise source label for loaded measurements, or empty string."""
    if measurements is None:
        return ""
    if measurements.source_image:
        return f"{measurements.source_desc} [image={measurements.source_image}]"
    return measurements.source_desc


@dataclass(frozen=True)
class _ParsedSourceMeta:
    """Validated provenance strings unpacked from measurements `source` metadata."""

    desc: str
    kind: str
    image: str
    scope: str
    chip: str
    model: str
    phase: str
    batch: int | None = None
    tp: int | None = None
    ep: int | None = None
    dp: int | None = None
    pp: int = 1
    dcp: int | None = None
    pcp: int | None = None
    step_unit: StepUnit = ""


def reject_unknown_keys(
    mapping: Mapping[str, object], allowed: frozenset[str], context: str
) -> None:
    """Raise `MegakernelConfigError` when `mapping` contains undocumented keys."""
    if unknown := sorted(set(mapping) - allowed):
        msg = f"Unknown {context} key(s): {', '.join(unknown)}"
        raise errors.MegakernelConfigError(msg)


def _parse_optional_pow2_source_int(
    source_map: Mapping[str, object], key: str
) -> int | None:
    """Parse an optional positive power-of-two integer field under `source`."""
    raw_val = source_map.get(key)
    if raw_val is None:
        return None
    parsed = _checked_int(raw_val, f"source.{key}", lo=1)
    if (parsed & (parsed - 1)) != 0:
        msg = f"source.{key} must be a power of 2 >= 1, got {parsed!r}"
        raise errors.MegakernelConfigError(msg)
    return parsed


def _parse_optional_pos_source_int(
    source_map: Mapping[str, object], key: str
) -> int | None:
    """Parse an optional positive integer field under `source`."""
    raw_val = source_map.get(key)
    return None if raw_val is None else _checked_int(raw_val, f"source.{key}", lo=1)


def _parse_measurements_source(
    payload: Mapping[str, object], file_label: str
) -> _ParsedSourceMeta:
    """Parse and validate the `source` metadata block in measurements JSON."""
    source_map = optional_mapping(payload.get("source"), "source")
    reject_unknown_keys(source_map, MEASUREMENTS_SOURCE_KEYS, "source")
    for text_key in ("desc", "provenance"):
        if text_key in source_map:
            scalar_str(source_map[text_key], f"source.{text_key}")
    kind = scalar_str(source_map.get("kind", "trace"), "source.kind")
    src_file = scalar_str(source_map.get("file", file_label), "source.file")
    image = scalar_str(source_map.get("image", ""), "source.image").strip()
    scope = scalar_str(source_map.get("scope", ""), "source.scope").strip()
    if scope not in VALID_SOURCE_SCOPES:
        msg = (
            f"source.scope must be one of {sorted(VALID_SOURCE_SCOPES)}, got {scope!r}"
        )
        raise errors.MegakernelConfigError(msg)
    source_batch = _parse_optional_pos_source_int(source_map, "batch")
    source_tp = _parse_optional_pow2_source_int(source_map, "tp")
    source_ep = _parse_optional_pos_source_int(source_map, "ep")
    source_dp = _parse_optional_pos_source_int(source_map, "dp")
    raw_pp = source_map.get("pp")
    source_pp = 1 if raw_pp is None else _checked_int(raw_pp, "source.pp", lo=1)
    source_dcp = _parse_optional_pow2_source_int(source_map, "dcp")
    source_pcp = _parse_optional_pow2_source_int(source_map, "pcp")
    raw_step_unit = source_map.get("step_unit")
    step_unit_raw = (
        ""
        if raw_step_unit is None
        else scalar_str(raw_step_unit, "source.step_unit").strip()
    )
    if step_unit_raw == "":
        step_unit: StepUnit = ""
    elif step_unit_raw == "per_stage":
        step_unit = "per_stage"
    elif step_unit_raw == "e2e":
        step_unit = "e2e"
    else:
        msg = (
            f"source.step_unit must be one of {sorted(VALID_STEP_UNITS)}, "
            f"got {step_unit_raw!r}"
        )
        raise errors.MegakernelConfigError(msg)
    chip = scalar_str(source_map.get("chip", ""), "source.chip").strip()
    model = scalar_str(source_map.get("model", ""), "source.model").strip()
    phase = scalar_str(source_map.get("phase", ""), "source.phase").strip()
    return _ParsedSourceMeta(
        desc=f"{kind}:{src_file}",
        kind=kind,
        image=image,
        scope=scope,
        chip=chip,
        model=model,
        phase=phase,
        batch=source_batch,
        tp=source_tp,
        ep=source_ep,
        dp=source_dp,
        pp=source_pp,
        dcp=source_dcp,
        pcp=source_pcp,
        step_unit=step_unit,
    )


def _canonicalize_model_name(raw_name: str) -> str:
    """Return canonical lowercase model identifier via preset aliases or path stem."""
    cleaned = raw_name.strip()
    if not cleaned:
        return ""
    models_mod = importlib.import_module(".models", __package__)

    try:
        return models_mod.resolve_model_profile(cleaned).name.strip().lower()
    except (
        errors.MegakernelConfigError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        RecursionError,
    ):
        path = Path(cleaned)
        if path.name.lower() == "config.json" and path.parent.name:
            return path.parent.name.lower()
        if cleaned.lower().endswith(".json"):
            return path.stem.lower()
        if cleaned.startswith(("/", ".")) or "\\" in cleaned:
            return (path.name or cleaned.strip("/").split("/")[-1]).lower()
        return cleaned.lower()


def _validate_source_chip(source_chip: str, chip_name: str) -> None:
    """Reject non-empty `source.chip` values that differ from `chip_name`."""
    cleaned_source = source_chip.strip()
    if not cleaned_source:
        return
    resolved_source = _normalize_chip_name(cleaned_source)
    resolved_target = _normalize_chip_name(chip_name)
    if resolved_source != resolved_target:
        msg = (
            f"Measurements source.chip {source_chip!r} ({resolved_source}) "
            f"does not match requested chip {chip_name!r} ({resolved_target})"
        )
        raise errors.MegakernelConfigError(msg)


def _validate_source_model(source_model: str, model_name: str | None) -> None:
    """Reject non-empty `source.model` values that differ from `model_name`."""
    cleaned_source = source_model.strip()
    if not cleaned_source or model_name is None:
        return
    resolved_source = _canonicalize_model_name(cleaned_source)
    resolved_target = _canonicalize_model_name(model_name)
    if resolved_source != resolved_target:
        msg = (
            f"Measurements source.model {source_model!r} ({resolved_source}) "
            f"does not match requested model {model_name!r} ({resolved_target})"
        )
        raise errors.MegakernelConfigError(msg)


def _validate_source_phase(source_phase: str, phase_name: str | None) -> None:
    """Reject non-empty `source.phase` values that differ from `phase_name`."""
    cleaned_source = source_phase.strip()
    if not cleaned_source or phase_name is None:
        return
    resolved_source = cleaned_source.lower()
    resolved_target = phase_name.strip().lower()
    if resolved_source != resolved_target:
        msg = (
            f"Measurements source.phase {source_phase!r} "
            f"does not match requested phase {phase_name!r}"
        )
        raise errors.MegakernelConfigError(msg)


def _check_required_source_axis(
    reasons: list[str],
    axis: str,
    source_val: int | None,
    target_val: int,
    *,
    require_source_dims: bool,
) -> None:
    """Append `missing_source_<axis>` or `<axis>` when a required axis mismatches."""
    if source_val is None:
        if require_source_dims:
            reasons.append(f"missing_source_{axis}")
    elif source_val != target_val:
        reasons.append(axis)


def _optional_axis_mismatches(
    source_val: int | None,
    target_val: int,
    default_val: int,
    *,
    require_source_dims: bool,
) -> bool:
    """Return True when an explicit axis or required default mismatches."""
    if source_val is not None:
        return source_val != target_val
    return require_source_dims and target_val != default_val


def _dcp_ep_mismatches(
    measurements: MeasurementsData,
    workload: WorkloadSpec,
    eff_mesh: tuple[int, int, int],
    *,
    require_source_dims: bool,
    profile: ModelProfile | None,
) -> list[str]:
    """Return `ep` and `dcp` mismatch tags with `tp=1` promotion and gcd EP."""
    eff_tp, eff_dcp, eff_pcp = eff_mesh
    mismatches: list[str] = []
    if measurements.source_ep is not None:
        if measurements.source_ep != workload.ep:
            mismatches.append("ep")
    elif require_source_dims and profile is not None and profile.num_experts > 0:
        default_ep = int(
            importlib.import_module(".vmem", __package__).default_ep_degree(
                profile, eff_tp, workload.dp, eff_pcp
            )
        )
        if workload.ep != default_ep:
            mismatches.append("ep")
    if measurements.source_dcp is not None:
        if measurements.source_dcp != eff_dcp:
            mismatches.append("dcp")
    elif (
        require_source_dims
        and eff_dcp > 1
        and not (workload.tp == 1 and eff_dcp == eff_tp)
    ):
        mismatches.append("dcp")
    return mismatches


def _workload_dim_mismatches(
    measurements: MeasurementsData,
    workload: WorkloadSpec,
    *,
    require_source_dims: bool,
    profile: ModelProfile | None = None,
) -> list[str]:
    """Return ordered `(batch, tp, ep, dp, pp, step_unit, dcp, pcp)` mismatches."""
    reasons: list[str] = []
    vmem_mod = importlib.import_module(".vmem", __package__)
    eff_tp = int(vmem_mod.effective_tp(workload))
    eff_pcp = int(vmem_mod.effective_pcp(workload))
    eff_dcp = int(vmem_mod.effective_dcp(workload))
    _check_required_source_axis(
        reasons,
        "batch",
        measurements.source_batch,
        workload.batch,
        require_source_dims=require_source_dims,
    )
    _check_required_source_axis(
        reasons,
        "tp",
        measurements.source_tp,
        eff_tp,
        require_source_dims=require_source_dims,
    )
    if _optional_axis_mismatches(
        measurements.source_dp,
        workload.dp,
        1,
        require_source_dims=require_source_dims,
    ):
        reasons.append("dp")
    if measurements.source_pp != workload.pp:
        reasons.append("pp")
    elif workload.pp > 1 and measurements.step_unit == "":
        reasons.append("step_unit")
    if _optional_axis_mismatches(
        measurements.source_pcp,
        eff_pcp,
        1,
        require_source_dims=require_source_dims,
    ):
        reasons.append("pcp")
    reasons.extend(
        _dcp_ep_mismatches(
            measurements,
            workload,
            (eff_tp, eff_dcp, eff_pcp),
            require_source_dims=require_source_dims,
            profile=profile,
        )
    )
    return reasons


def _workload_mismatch_reasons(
    measurements: MeasurementsData,
    workload: WorkloadSpec,
    *,
    require_source_dims: bool = True,
    profile: ModelProfile | None = None,
    chip_name: str | None = None,
) -> tuple[str, ...]:
    """Return ordered provenance mismatches invalidating workload-scoped fields."""
    reasons: list[str] = []
    if (
        chip_name is not None
        and (src_chip := measurements.source_chip.strip())
        and _normalize_chip_name(src_chip) != _normalize_chip_name(chip_name)
    ):
        reasons.append("chip")
    if (
        profile is not None
        and (src_model := measurements.source_model.strip())
        and _canonicalize_model_name(src_model)
        != _canonicalize_model_name(profile.name)
    ):
        reasons.append("model")
    if (
        src_phase := measurements.source_phase.strip()
    ) and src_phase.lower() != workload.phase.strip().lower():
        reasons.append("phase")
    reasons.extend(
        _workload_dim_mismatches(
            measurements,
            workload,
            require_source_dims=require_source_dims,
            profile=profile,
        )
    )
    return tuple(reasons)


def measurements_for_phase(
    measurements: MeasurementsData | None, phase: str
) -> MeasurementsData | None:
    """Drop phase- and workload-scoped timings when reusing on another phase."""
    if (
        measurements is None
        or not measurements.source_phase
        or measurements.source_phase.strip().lower() == phase.strip().lower()
    ):
        return measurements
    return replace(
        measurements,
        source_phase="",
        step_coverage=None,
        step_time_us=None,
        per_op_step_us=None,
        host_head_p50_us=None,
        host_head_p90_us=None,
        host_head_n=0,
    )


def measurements_for_workload(
    measurements: MeasurementsData | None,
    workload: WorkloadSpec,
    *,
    require_source_dims: bool = True,
    profile: ModelProfile | None = None,
    chip_name: str | None = None,
) -> MeasurementsData | None:
    """Scope hardware, phase, and workload measurement fields to `workload`."""
    if measurements is None:
        return None
    scoped = measurements
    if (
        chip_name is not None
        and (src_chip := scoped.source_chip.strip())
        and _normalize_chip_name(src_chip) != _normalize_chip_name(chip_name)
    ):
        scoped = replace(
            scoped,
            source_chip="",
            launch_gap_p50_us=None,
            launch_gap_p90_us=None,
            launch_gap_n=0,
            collective_calls=(),
            dcn_bw_gbps=None,
            ring_plan=None,
        )
    if (
        profile is not None
        and (src_model := scoped.source_model.strip())
        and _canonicalize_model_name(src_model)
        != _canonicalize_model_name(profile.name)
    ):
        scoped = replace(
            scoped,
            source_model="",
            step_coverage=None,
            step_time_us=None,
            per_op_step_us=None,
            host_head_p50_us=None,
            host_head_p90_us=None,
            host_head_n=0,
        )
    scoped = measurements_for_phase(scoped, workload.phase) or scoped
    present_fields = tuple(
        field_name
        for field_name, val in (
            ("step_time_us", measurements.step_time_us),
            ("per_op_step_us", measurements.per_op_step_us),
            ("step_coverage", measurements.step_coverage),
            ("host_head_us", measurements.host_head_p50_us),
        )
        if val is not None
    )
    if not present_fields:
        return scoped
    reasons = _workload_mismatch_reasons(
        measurements,
        workload,
        require_source_dims=require_source_dims,
        profile=profile,
        chip_name=chip_name,
    )
    if not reasons:
        return scoped
    flag = (
        f"workload_measurements_dropped({','.join(present_fields)};"
        f"mismatch={','.join(reasons)})"
    )
    existing_flags = scoped.workload_scope_flags
    merged_flags = existing_flags if flag in existing_flags else (*existing_flags, flag)
    return replace(
        scoped,
        step_coverage=None,
        step_time_us=None,
        per_op_step_us=None,
        host_head_p50_us=None,
        host_head_p90_us=None,
        host_head_n=0,
        workload_scope_flags=merged_flags,
    )


def _parse_one_collective_call(idx: int, entry: Mapping[str, object]) -> CollectiveCall:
    """Validate and normalize one collective call mapping from JSON."""
    prefix = f"collectives[{idx}]"
    reject_unknown_keys(entry, MEASUREMENTS_COLLECTIVE_KEYS, prefix)
    if "latency_us" not in entry:
        msg = f"{prefix} missing required 'latency_us'"
        raise errors.MegakernelConfigError(msg)
    latency_us = _checked_float(entry["latency_us"], f"{prefix}.latency_us")
    group_size = _checked_int(
        entry.get("group_size", MIN_COLLECTIVE_GROUP_SIZE),
        f"{prefix}.group_size",
        lo=MIN_COLLECTIVE_GROUP_SIZE,
    )
    sample_count = _checked_int(entry.get("n", 1), f"{prefix}.n", lo=0)
    raw_bytes = entry.get("bytes")
    msg_bytes = (
        None if raw_bytes is None else _checked_int(raw_bytes, f"{prefix}.bytes", lo=0)
    )
    op_raw = entry.get("op")
    op_norm = (
        ""
        if op_raw is None
        else scalar_str(op_raw, f"{prefix}.op").strip().lower().replace("_", "-")
    )
    path_raw = entry.get("path")
    path_val = (
        COLLECTIVE_PATH_XLA
        if path_raw is None
        else scalar_str(path_raw, f"{prefix}.path")
    )
    if path_val not in VALID_COLLECTIVE_PATHS:
        valid = sorted(VALID_COLLECTIVE_PATHS)
        msg = f"{prefix}.path must be in {valid}, got {path_val!r}"
        raise errors.MegakernelConfigError(msg)
    mean_us = _opt_float(entry.get("mean_latency_us"), f"{prefix}.mean_latency_us")
    return CollectiveCall(
        path=path_val,
        op=op_norm,
        group_size=group_size,
        latency_us=latency_us,
        n=sample_count,
        mean_latency_us=mean_us,
        bytes=msg_bytes,
    )


def _parse_collective_calls(raw_collectives: object) -> tuple[CollectiveCall, ...]:
    """Parse and normalize measured collective call entries from JSON."""
    if raw_collectives is None:
        return ()
    if type(raw_collectives) is not list:
        msg = f"collectives must be a list, got {type(raw_collectives).__name__}"
        raise errors.MegakernelConfigError(msg)
    calls: list[CollectiveCall] = []
    for idx, item in enumerate(raw_collectives):
        entry = as_mapping(item)
        if entry is None:
            msg = f"collectives[{idx}] must be a mapping"
            raise errors.MegakernelConfigError(msg)
        calls.append(_parse_one_collective_call(idx, entry))
    return tuple(calls)


def _parse_ring_plan(ring_plan_raw: object) -> RingPlan | None:
    """Parse an optional RingPlan mapping from measurements JSON."""
    if ring_plan_raw is None:
        return None
    ring_map = optional_mapping(ring_plan_raw, "ring_plan")
    reject_unknown_keys(ring_map, ALLOWED_RING_PLAN_KEYS, "ring_plan")
    defaults = (
        ("dense_slots", 2),
        ("expert_slots", 2),
        ("dense_slot_bytes", CORE_LIMITS.dense_slot_bytes),
        ("expert_slot_bytes", CORE_LIMITS.expert_slot_bytes),
        ("compiler_spill_reserve_bytes", 0),
    )
    vals = {k: scalar_int(ring_map.get(k, d), f"ring_plan.{k}") for k, d in defaults}
    return RingPlan(**vals)


def _load_measurements_payload(
    target: object, chip_name: str
) -> tuple[Mapping[str, object], str]:
    """Resolve and validate the top-level measurements JSON mapping."""
    if isinstance(target, Mapping):
        return target, "inline_mapping"
    if not isinstance(target, (str, Path)):
        msg = (
            "Measurements target must be a path or mapping, "
            f"got {type(target).__name__}"
        )
        raise errors.MegakernelConfigError(msg)
    target_str = str(target).strip()
    if not target_str:
        msg = "Measurements target path must not be empty"
        raise errors.MegakernelConfigError(msg)
    if target_str in PUBLIC_MEASUREMENT_ALIASES:
        path = public_calibration_path(chip_name)
        if path is None or not path.is_file():
            msg = f"No bundled architectural priors found for chip {chip_name!r}"
            raise errors.MegakernelConfigError(msg)
    else:
        path = Path(target_str)
        if not path.is_file():
            msg = f"Missing measurements file: {path}"
            raise errors.MegakernelConfigError(msg)
    try:
        parsed: object = load_strict_json(path.read_text("utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        msg = f"Invalid JSON in measurements file {path}: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    if not isinstance(parsed, Mapping):
        msg = f"Measurements file {path} must contain a JSON object"
        raise errors.MegakernelConfigError(msg)
    return parsed, path.name


def _parse_nonneg_quantiles(
    payload: Mapping[str, object],
    field_name: str,
    *,
    allowed_keys: frozenset[str] = MEASUREMENTS_QUANTILE_KEYS,
) -> tuple[float | None, float | None, int]:
    """Parse optional `{p50, p90, n}` quantile statistics in microseconds."""
    stats_map = optional_mapping(payload.get(field_name), field_name)
    if not stats_map:
        return None, None, 0
    reject_unknown_keys(stats_map, allowed_keys, field_name)
    if "p50" not in stats_map:
        msg = f"{field_name} requires 'p50' when non-empty"
        raise errors.MegakernelConfigError(msg)
    p50_us = _checked_float(stats_map["p50"], f"{field_name}.p50")
    p90_us = _checked_float(stats_map.get("p90", p50_us), f"{field_name}.p90")
    if p90_us < p50_us:
        msg = f"{field_name}.p90 ({p90_us}) must be >= p50 ({p50_us})"
        raise errors.MegakernelConfigError(msg)
    if (idle_raw := stats_map.get("step_idle_gap_us")) is not None:
        _checked_float(idle_raw, f"{field_name}.step_idle_gap_us")
    if (layers_raw := stats_map.get("num_layers_norm")) is not None:
        _checked_int(layers_raw, f"{field_name}.num_layers_norm", lo=1)
    if (unit_raw := stats_map.get("unit")) is not None:
        scalar_str(unit_raw, f"{field_name}.unit")
    return p50_us, p90_us, _checked_int(stats_map.get("n", 0), f"{field_name}.n", lo=0)


def _parse_step_time(
    step_time_raw: object,
    field_name: str = "step_time_us",
    *,
    strictly_positive: bool = False,
) -> float | None:
    """Parse optional step latency scalar or `{p50: ...}` mapping."""
    if step_time_raw is None:
        return None
    if isinstance(step_time_raw, Mapping):
        if not step_time_raw:
            return None
        reject_unknown_keys(step_time_raw, MEASUREMENTS_STEP_TIME_KEYS, field_name)
        if "p50" not in step_time_raw:
            msg = f"{field_name} mapping requires 'p50'"
            raise errors.MegakernelConfigError(msg)
        p50_us = _checked_float(
            step_time_raw["p50"], f"{field_name}.p50", strict_lo=strictly_positive
        )
        if (raw_p90 := step_time_raw.get("p90")) is not None:
            p90_us = _checked_float(
                raw_p90, f"{field_name}.p90", strict_lo=strictly_positive
            )
            if p90_us < p50_us:
                msg = f"{field_name}.p90 ({p90_us}) must be >= p50 ({p50_us})"
                raise errors.MegakernelConfigError(msg)
        if (raw_n := step_time_raw.get("n")) is not None:
            _checked_int(raw_n, f"{field_name}.n", lo=0)
        return p50_us
    return _checked_float(step_time_raw, field_name, strict_lo=strictly_positive)


def _parse_step_coverage(coverage_raw: object) -> float | None:
    """Parse and validate optional `step_coverage` mapping."""
    coverage_map = optional_mapping(coverage_raw, "step_coverage")
    if not coverage_map:
        return None
    reject_unknown_keys(coverage_map, MEASUREMENTS_STEP_COVERAGE_KEYS, "step_coverage")
    if (cov_n := coverage_map.get("n")) is not None:
        _checked_int(cov_n, "step_coverage.n", lo=0)
    if (cov_basis := coverage_map.get("basis")) is not None:
        scalar_str(cov_basis, "step_coverage.basis")
    return (
        _checked_float(
            coverage_map["fused_eligible_fraction"],
            "step_coverage.fused_eligible_fraction",
            hi=1.0,
            strict_lo=True,
        )
        if "fused_eligible_fraction" in coverage_map
        else None
    )


def load_measurements(
    target: object,
    *,
    chip_name: str = "tpu7x",
    model_name: str | None = None,
    phase_name: str | None = None,
) -> MeasurementsData:
    """Load and validate an `advisor.measurements.v1` JSON file or mapping."""
    if type(target) is MeasurementsData:
        _validate_source_chip(target.source_chip, chip_name)
        _validate_source_model(target.source_model, model_name)
        _validate_source_phase(target.source_phase, phase_name)
        return target
    payload, file_label = _load_measurements_payload(target, chip_name)
    reject_unknown_keys(payload, MEASUREMENTS_TOP_LEVEL_KEYS, "measurements")
    if payload.get("schema") != MEASUREMENTS_SCHEMA:
        msg = (
            f"Unsupported measurements schema {payload.get('schema')!r}; "
            f"expected {MEASUREMENTS_SCHEMA!r}"
        )
        raise errors.MegakernelConfigError(msg)
    src_meta = _parse_measurements_source(payload, file_label)
    _validate_source_chip(src_meta.chip, chip_name)
    _validate_source_model(src_meta.model, model_name)
    _validate_source_phase(src_meta.phase, phase_name)
    lg_p50, lg_p90, lg_n = _parse_nonneg_quantiles(payload, "launch_gap_us")
    head_p50, head_p90, head_n = _parse_nonneg_quantiles(
        payload, "host_head_us", allowed_keys=MEASUREMENTS_HOST_HEAD_KEYS
    )
    return MeasurementsData(
        source_desc=src_meta.desc,
        source_kind=src_meta.kind,
        source_image=src_meta.image,
        source_scope=src_meta.scope,
        source_chip=src_meta.chip,
        source_model=src_meta.model,
        source_phase=src_meta.phase,
        source_batch=src_meta.batch,
        source_tp=src_meta.tp,
        source_ep=src_meta.ep,
        source_dp=src_meta.dp,
        source_pp=src_meta.pp,
        source_dcp=src_meta.dcp,
        source_pcp=src_meta.pcp,
        step_unit=src_meta.step_unit,
        launch_gap_p50_us=lg_p50,
        launch_gap_p90_us=lg_p90,
        launch_gap_n=lg_n,
        collective_calls=_parse_collective_calls(payload.get("collectives")),
        step_coverage=_parse_step_coverage(payload.get("step_coverage")),
        step_time_us=_parse_step_time(
            payload.get("step_time_us"), "step_time_us", strictly_positive=True
        ),
        per_op_step_us=_parse_step_time(
            payload.get("per_op_step_us"), "per_op_step_us", strictly_positive=True
        ),
        host_head_p50_us=head_p50,
        host_head_p90_us=head_p90,
        host_head_n=head_n,
        dcn_bw_gbps=_opt_float(
            payload.get("dcn_bw_gbps"), "dcn_bw_gbps", strict_lo=True
        ),
        ring_plan=_parse_ring_plan(payload.get("ring_plan")),
    )


@dataclass(frozen=True)
class EfficiencySpec:
    """ASSUMED achievable unit utilization priors and brackets vs peak rates."""

    BRACKETS: ClassVar[Mapping[str, tuple[float, float]]] = EFFICIENCY_BRACKETS

    eta_hbm: float = 0.82
    eta_dense: float = 0.72
    eta_moe_grouped: float = 0.50
    eta_ici: float = 0.75

    def __post_init__(self) -> None:
        """Validate all utilization efficiencies lie strictly in (0, 1]."""
        for name in ("eta_hbm", "eta_dense", "eta_moe_grouped", "eta_ici"):
            _checked_float(
                getattr(self, name), f"EfficiencySpec.{name}", hi=1.0, strict_lo=True
            )


def validate_table_overrides_tuple(overrides: object, field_name: str) -> None:
    """Validate `tuple[tuple[str, bool], ...]` host-table override pairs."""
    if type(overrides) is not tuple:
        msg = f"{field_name} must be a tuple"
        raise errors.MegakernelConfigError(msg)
    seen_names: set[str] = set()
    for index, entry in enumerate(overrides):
        if type(entry) is not tuple or len(entry) != PAIR_LENGTH:
            msg = f"{field_name}[{index}] must be a (str, bool) tuple, got {entry!r}"
            raise errors.MegakernelConfigError(msg)
        table_name, is_hbm = entry
        if type(table_name) is not str or not table_name.strip():
            msg = (
                f"{field_name}[{index}][0] must be a non-empty string, "
                f"got {table_name!r}"
            )
            raise errors.MegakernelConfigError(msg)
        cleaned_name = table_name.strip()
        if cleaned_name in seen_names:
            msg = f"Duplicate host table override for {cleaned_name!r} in {field_name}"
            raise errors.MegakernelConfigError(msg)
        seen_names.add(cleaned_name)
        scalar_bool(is_hbm, f"{field_name}[{index}][1]")


def align_batch_to_dp(batch: int, dp: int) -> int:
    """Round `batch` up to the smallest positive multiple of `dp`."""
    dp_ranks = max(1, dp)
    return dp_ranks * max(1, (batch + dp_ranks - 1) // dp_ranks)


@dataclass(frozen=True)
class WorkloadSpec:
    """Serving request geometry, VMEM budget, and multi-buffering configuration."""

    phase: Phase = "decode"
    batch: int = 16
    isl: int = 4096
    osl: int = 1024
    context: int = 0
    prefix_hit_rate: float = 0.0
    spec_tokens: int = 0
    chunk_size: int = 0
    microbatches: int = 0
    tp: int = 8
    pp: int = 1
    dp: int = 1
    ep: int = 1
    kv_split: int = 1
    dcp: int = 1
    pcp: int = 1
    segment_layers: int = 0
    layer_groups: tuple[int, ...] = ()
    moe_mode: MoEMode = "masked_on_chip"
    vmem_alias: bool = True
    vmem_fit_headroom: bool = False
    tiles: Tiles | None = None
    op_overhead_us: float = 0.0
    vmem_budget_mib: float | None = None
    dma_buffers: int = 2
    ring_plan: RingPlan | None = None
    objective: ObjectiveMode = "step"
    hbm_utilization_cap: float = HBM_UTILIZATION_CAP
    dispatch_regime: DispatchRegime = "auto"
    efficiency: EfficiencySpec = EfficiencySpec()
    # Most rows a multi-layer fused decode or verify call executes before tiling.
    # 0 applies no per-call row cap (limited by VMEM; core legality still checks
    # CORE_LIMITS.max_batch_rows and default bucket tops).
    max_rows_per_call: int = 0
    host_head_per_op_us: float = 0.0
    host_head_fused_us: float = 0.0
    host_head_explicit: bool = False
    per_op_step_us: float | None = None
    step_coverage: float | None = None
    batch_explicit: bool = False
    # True when the caller explicitly fixed moe_mode rather than leaving it unpinned.
    moe_mode_explicit: bool = False
    latent_proj_tp: int = 0
    # Optional explicit step execution override (`None` inherits `layout_execution`).
    execution: ExecutionMode | None = None
    # Optional explicit per-table HBM overrides (`None` inherits layout overrides;
    # `()` explicitly clears layout overrides).
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] | None = None
    # Layout-level execution default set by `with_layout`.
    layout_execution: ExecutionMode = "full"
    # Layout-level host-table HBM defaults set by `with_layout`.
    layout_host_table_hbm_overrides: tuple[tuple[str, bool], ...] = ()
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE

    @property
    def effective_execution(self) -> ExecutionMode:
        """Return explicit user execution override if set, else layout default."""
        return self.execution if self.execution is not None else self.layout_execution

    @property
    def effective_host_table_hbm_overrides(self) -> tuple[tuple[str, bool], ...]:
        """Return effective host-table HBM overrides merged over layout defaults."""
        if self.host_table_hbm_overrides is None:
            return self.layout_host_table_hbm_overrides
        if not self.host_table_hbm_overrides:
            return ()
        merged = dict(self.layout_host_table_hbm_overrides)
        merged.update(self.host_table_hbm_overrides)
        return tuple(merged.items())

    def _validate_literals_and_bools(self) -> None:
        """Enforce exact string literals and strict boolean flags."""
        literal_checks: tuple[tuple[str, tuple[object, ...]], ...] = (
            ("phase", get_args(Phase)),
            ("moe_mode", get_args(MoEMode)),
            ("objective", get_args(ObjectiveMode)),
            ("dispatch_regime", get_args(DispatchRegime)),
            ("layout_execution", get_args(ExecutionMode)),
        )
        for name, allowed in literal_checks:
            val = getattr(self, name)
            if type(val) is not str or val not in allowed:
                msg = f"WorkloadSpec.{name} must be one of {list(allowed)}, got {val!r}"
                raise errors.MegakernelConfigError(msg)
        allowed_execution_modes = get_args(ExecutionMode)
        if self.execution is not None and (
            type(self.execution) is not str
            or self.execution not in allowed_execution_modes
        ):
            msg = (
                "WorkloadSpec.execution must be one of "
                f"{list(allowed_execution_modes)}, got {self.execution!r}"
            )
            raise errors.MegakernelConfigError(msg)
        for name in (
            "vmem_alias",
            "vmem_fit_headroom",
            "host_head_explicit",
            "batch_explicit",
            "moe_mode_explicit",
        ):
            scalar_bool(getattr(self, name), f"WorkloadSpec.{name}")
        if self.host_table_hbm_overrides is not None:
            validate_table_overrides_tuple(
                self.host_table_hbm_overrides, "WorkloadSpec.host_table_hbm_overrides"
            )
        validate_table_overrides_tuple(
            self.layout_host_table_hbm_overrides,
            "WorkloadSpec.layout_host_table_hbm_overrides",
        )

    def __post_init__(self) -> None:
        """Enforce single-field literal, bool, integer, and finite float invariants."""
        self._validate_literals_and_bools()
        pos_ints = (
            "batch",
            "tp",
            "pp",
            "dp",
            "ep",
            "kv_split",
            "dcp",
            "pcp",
            "kv_page_size",
        )
        nonneg_ints = (
            "isl",
            "osl",
            "context",
            "spec_tokens",
            "chunk_size",
            "microbatches",
            "segment_layers",
            "max_rows_per_call",
            "latent_proj_tp",
        )
        for lo, names in ((1, pos_ints), (0, nonneg_ints)):
            for name in names:
                _checked_int(getattr(self, name), f"WorkloadSpec.{name}", lo=lo)
        for idx, count in enumerate(self.layer_groups):
            _checked_int(count, f"WorkloadSpec.layer_groups[{idx}]", lo=1)
        if (
            type(self.dma_buffers) is not int
            or self.dma_buffers not in VALID_DMA_BUFFERS
        ):
            msg = (
                f"WorkloadSpec.dma_buffers must be in {VALID_DMA_BUFFERS}, "
                f"got {self.dma_buffers!r}"
            )
            raise errors.MegakernelConfigError(msg)
        _checked_float(self.prefix_hit_rate, "WorkloadSpec.prefix_hit_rate")
        if self.prefix_hit_rate >= 1.0:
            msg = (
                "WorkloadSpec.prefix_hit_rate must be in [0, 1), "
                f"got {self.prefix_hit_rate}"
            )
            raise errors.MegakernelConfigError(msg)
        float_checks: tuple[tuple[str, float, float | None, bool], ...] = (
            ("hbm_utilization_cap", 0.0, 1.0, True),
            ("vmem_budget_mib", float(MIN_VMEM_MIB), None, False),
            ("op_overhead_us", 0.0, None, False),
            ("host_head_per_op_us", 0.0, None, False),
            ("host_head_fused_us", 0.0, None, False),
            ("per_op_step_us", 0.0, None, True),
            ("step_coverage", 0.0, 1.0, True),
        )
        for name, lo, hi, strict_lo in float_checks:
            val = getattr(self, name)
            if val is not None:
                _checked_float(
                    val, f"WorkloadSpec.{name}", lo=lo, hi=hi, strict_lo=strict_lo
                )

    def with_layout(
        self,
        layout: ParallelLayout | ParallelismRecommendation,
        *,
        align_batch: bool = False,
        override_layer_groups: bool = False,
    ) -> WorkloadSpec:
        """Return a copy carrying `layout` axes, execution, groups, and `kv_split`."""
        eff_pcp = max(1, layout.pcp) if self.phase in ("prefill", "mixed") else 1
        eff_dcp = 1 if self.phase == "prefill" else max(1, layout.dcp)
        eff_tp = (
            eff_dcp
            if (layout.tp == 1 and eff_pcp == 1 and eff_dcp > 1)
            else max(1, layout.tp)
        )
        if self.kv_split > 1:
            if eff_dcp > 1 and eff_tp % eff_dcp == 0:
                kv_split = eff_dcp
            elif eff_dcp == 1 and eff_tp % self.kv_split == 0:
                kv_split = self.kv_split
            else:
                kv_split = 1
        else:
            kv_split = self.kv_split
        preserved_spec_tokens = (
            self.spec_tokens or layout.spec_tokens
            if self.phase in ("verify", "mixed")
            else self.spec_tokens
        )
        layer_groups = (
            layout.layer_groups
            if override_layer_groups
            else (layout.layer_groups or self.layer_groups)
        )
        return replace(
            self,
            batch=(
                align_batch_to_dp(self.batch, layout.dp) if align_batch else self.batch
            ),
            spec_tokens=preserved_spec_tokens,
            tp=layout.tp,
            ep=layout.ep,
            dp=layout.dp,
            pp=layout.pp,
            dcp=layout.dcp,
            pcp=layout.pcp,
            kv_split=kv_split,
            layer_groups=layer_groups,
            layout_execution=layout.execution,
            layout_host_table_hbm_overrides=layout.host_table_hbm_overrides,
        )


ALLOWED_WORKLOAD_MAPPING_KEYS: frozenset[str] = (
    frozenset(f.name for f in fields(WorkloadSpec)) | ALLOWED_EFFICIENCY_KEYS
)


@dataclass(frozen=True)
class ScopeEstimate:
    """Roofline and VMEM capacity estimate for one fusion scope."""

    scope: FusionScope
    feasible: bool
    reason: str
    ops_per_step: int
    vmem_static_mib: float
    max_vmem_tokens: int
    num_vmem_splits: int
    step_weight_gb: float
    critical_weight_gb: float | None
    act_hbm_mb: float
    moe_flop_factor: float
    roof_floor_us: float
    step_bound_us: float
    selected_dense_slots: int = 0
    selected_expert_slots: int = 0
    step_achievable_us: float = 0.0
    break_even_op_overhead_us: float = 0.0
    step_upper_us: float = 0.0
    compute_us: float = 0.0
    hbm_us: float = 0.0
    comm_us: float = 0.0
    fill_drain_us: float = 0.0
    launch_us: float = 0.0
    step_achievable_upper_us: float = 0.0
    support: SupportStatus = "outside_core_limits"
    blockers: tuple[str, ...] = ()
    step_weight_strict_gb: float = 0.0
    step_floor_strict_us: float = 0.0
    # Dense compute plus the routed-expert stage, max(routed HBM, MoE compute).
    # The core is max(hbm_us, chain_us + comm_us) when collectives overlap
    # inside one fused call (num_vmem_splits == 1), else
    # max(hbm_us, chain_us) + comm_us.
    chain_us: float = 0.0
    expert_mode: str = "none"
    host_head_us: float = 0.0
    break_even_host_head_delta_us: float = 0.0
    ranking_metric: str = "step_bound_us"
    binding_unit: str = "hbm"
    vmem_dynamic_mib: float = 0.0
    vmem_min_static_mib: float | None = field(default=None, repr=False)


def _strip_internal_scope_fields(payload: dict[str, object]) -> None:
    """Remove internal scope metadata keys from serialized `scopes` dicts."""
    scopes = payload.get("scopes")
    if isinstance(scopes, (list, tuple)):
        for scope_dict in scopes:
            if isinstance(scope_dict, dict):
                scope_dict.pop("vmem_min_static_mib", None)


class ParallelismComparisonRow(TypedDict):
    """Single layout comparison entry returned by `compare_parallelism_candidates`."""

    layout: str
    chips: int
    step_floor_us: float
    throughput_tok_s_per_chip: float
    recommended_scope: FusionScope
    hbm_fits: bool
    valid: bool


@dataclass(frozen=True)
class AdvisorReport:
    """First-principles physics fusion-scope verdict for a single workload.

    `hbm_fits` checks physical HBM capacity (`<= 1.00 * hbm_capacity_bytes`)
    to report hard physical OOM, whereas `hbm_pool_overflow` flags footprints
    exceeding `workload.hbm_utilization_cap` (defaulting to
    `HBM_UTILIZATION_CAP = 0.92` for non-KV runtime headroom).
    """

    model: str
    chip: str
    phase: Phase
    active_tokens: int
    effective_context: int
    vmem_budget_mib: float
    hbm_fits: bool
    hbm_used_gb: float
    hbm_capacity_gb: float
    ridge_dense_flop_per_byte: float
    step_arithmetic_intensity: float
    asymptotic_decode_intensity: float | None
    recommended_scope: FusionScope
    build_megakernel: bool
    rationale: str
    scopes: tuple[ScopeEstimate, ...]
    per_token_vmem_bytes: int = 0
    ridge_tokens: int = 0
    recommended_moe_mode: str = "dense_mlp"
    dma_buffers: int = 2
    verdict: str = "separate_likely"
    confidence: str = "prior_only"
    flags: tuple[str, ...] = ()
    metrics: dict[str, ProvenanceMetric] = field(default_factory=dict)
    unresolved_assumptions: tuple[dict[str, object], ...] = ()
    gain_basis: GainBasis = "fused_scope_device_estimate"
    coverage: str = DECODER_COVERAGE_STATEMENT
    hbm_pool_overflow: bool = False
    hbm_utilization_cap: float = HBM_UTILIZATION_CAP
    ranking_metric: str = "step_bound_us"
    binding_unit: str = "hbm"
    core_support: SupportStatus = "baseline"
    core_blockers: tuple[str, ...] = ()
    core_ready: bool = False
    core_ready_scope: FusionScope = "per_op"
    layout: str = ""
    step_floor_kind: StepFloorKind = "single"
    execution: ExecutionMode = "full"
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] = ()
    host_table_summary: tuple[str, ...] = field(default=(), repr=False)
    measurements_source: str = field(default="", repr=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize `AdvisorReport` to a JSON-compatible dictionary.

        Returns:
            Dictionary representation suitable for JSON serialization.
        """
        payload = asdict(self)
        payload.pop("measurements_source", None)
        payload.pop("host_table_summary", None)
        _strip_internal_scope_fields(payload)
        return payload


@dataclass(frozen=True)
class LayerGroupCandidate:
    """Evaluation of one layer-stack partition under fused `layer_group` pricing."""

    label: str
    layer_groups: tuple[int, ...]
    num_groups: int
    feasible: bool
    max_vmem_tokens: int
    num_vmem_splits: int
    step_bound_us: float
    step_achievable_us: float
    step_upper_us: float
    is_listed: bool = False
    moe_mode: MoEMode = "masked_on_chip"


@dataclass(frozen=True)
class LayerGroupSearchReport:
    """Comparison of candidate `layer_group` partitions against `per_op`."""

    model: str
    chip: str
    phase: Phase
    layout: str
    active_tokens: int
    per_op_step_bound_us: float
    per_op_step_achievable_us: float
    per_op_step_upper_us: float
    listed_layer_groups: tuple[int, ...]
    listed_step_bound_us: float | None
    best: LayerGroupCandidate | None
    gap_vs_per_op_us: float
    gap_vs_per_op_pct: float
    gap_vs_listed_us: float | None
    gap_vs_listed_pct: float | None
    candidates: tuple[LayerGroupCandidate, ...]
    note: str
    measurements_source: str = field(default="", repr=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize layer-group search summary to a JSON-ready dictionary."""
        payload = asdict(self)
        payload.pop("measurements_source", None)
        _strip_internal_scope_fields(payload)
        return payload


def format_parallel_layout_label(
    layout: WorkloadSpec | ParallelismRecommendation | ParallelLayout,
) -> str:
    """Return layout axes as `TP8 x EP8 x DCP4`, omitting degree-1 axes."""
    axes = (
        ("TP", layout.tp),
        ("DP", layout.dp),
        ("EP", layout.ep),
        ("PP", layout.pp),
        ("PCP", layout.pcp),
        ("DCP", layout.dcp),
    )
    return " x ".join(f"{name}{deg}" for name, deg in axes if deg > 1) or "TP1"


@dataclass(frozen=True)
class ParallelismRecommendation:
    """Auto-derived balanced TPU parallelism layout for bare-minimum queries."""

    tp: int
    ep: int
    dp: int
    pp: int
    topology: str
    hbm_used_gb: float
    hbm_capacity_gb: float
    step_weight_gb: float
    auto_selected: bool = True
    dcp: int = 1
    pcp: int = 1
    source: str = ""
    layer_groups: tuple[int, ...] = ()
    execution: ExecutionMode = "full"
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] = ()
    spec_tokens: int = 0

    def label(self) -> str:
        """Return the layout as `TP8 x EP8 x DCP4`, omitting degree-1 axes."""
        return format_parallel_layout_label(self)


@dataclass(frozen=True)
class DisaggHandoffSpec:
    """Per-request KV and recurrent state wire payload and DCN transfer floor."""

    isl: int
    kv_wire_mb: float
    state_wire_mb: float
    total_wire_mb: float
    dcn_bw_gbps: float
    dcn_bw_gbps_bracket: tuple[float, float]
    dcn_xfer_ms: float
    dcn_xfer_bracket_ms: tuple[float, float]
    dcn_provenance: Literal["ASSUMED", "MEASURED"] = "ASSUMED"


@dataclass(frozen=True)
class RegimeEntry:
    """Evaluation summary for one canonical serving request regime."""

    label: str
    phase: Phase
    active_tokens: int
    effective_context: int
    step_arithmetic_intensity: float
    max_vmem_tokens: int
    num_vmem_splits: int
    recommended_scope: FusionScope
    recommended_moe_mode: str
    step_bound_us: float
    rationale: str
    layout: str = ""
    step_upper_us: float = 0.0
    verdict: str = "separate_likely"
    confidence: str = "prior_only"
    hbm_fits: bool = True
    hbm_pool_overflow: bool = False
    flags: tuple[str, ...] = ()
    metrics: dict[str, ProvenanceMetric] = field(default_factory=dict)
    unresolved_assumptions: tuple[dict[str, object], ...] = ()
    # Serialized ScopeEstimate dicts across all evaluated fusion scopes.
    scopes: tuple[dict[str, object], ...] = ()
    workload: dict[str, object] = field(default_factory=dict)
    step_achievable_us: float = 0.0
    step_achievable_upper_us: float = 0.0
    step_floor_strict_us: float = 0.0
    gain_basis: GainBasis = "fused_scope_device_estimate"
    ranking_metric: str = "step_bound_us"
    binding_unit: str = "hbm"
    core_support: SupportStatus = "baseline"
    core_blockers: tuple[str, ...] = ()
    core_ready: bool = False
    core_ready_scope: FusionScope = "per_op"
    step_floor_kind: StepFloorKind = "single"

    def to_dict(self) -> dict[str, object]:
        """Serialize `RegimeEntry` to a JSON-compatible dictionary."""
        payload = asdict(self)
        _strip_internal_scope_fields(payload)
        return payload


@dataclass(frozen=True)
class AdvisorSweepReport:
    """Multi-regime physics crossover report across canonical request regimes."""

    model: str
    chip: str
    parallelism: ParallelismRecommendation
    vmem_budget_mib: float
    vmem_static_mib: float
    per_token_vmem_bytes: int
    vmem_breakdown_bytes: dict[str, int]
    max_vmem_tokens: int
    ridge_dense_flop_per_byte: float
    ridge_tokens: int
    regimes: tuple[RegimeEntry, ...]
    tailoring_guide: tuple[str, ...]
    dma_buffers: int = 2
    vmem_reference_scope: FusionScope = "whole_step"
    prefill_parallelism: ParallelismRecommendation | None = None
    saturation_parallelism: ParallelismRecommendation | None = None
    disagg_handoff: DisaggHandoffSpec | None = None
    chip_sources: Mapping[str, str] = field(default_factory=dict)
    model_sources: Mapping[str, str] = field(default_factory=dict)
    chip_spec: ChipSpec | None = None
    layer_group_search: LayerGroupSearchReport | None = None
    model_profile: ModelProfile | None = None
    submodule_labels: Mapping[str, str] = field(default_factory=dict)
    vmem_min_static_mib: float | None = field(default=None, repr=False)
    measurements_source: str = field(default="", repr=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize `AdvisorSweepReport` to a JSON-compatible dictionary."""
        payload = asdict(self)
        payload.pop("measurements_source", None)
        payload.pop("vmem_min_static_mib", None)
        if self.layer_group_search is not None:
            payload["layer_group_search"] = self.layer_group_search.to_dict()
        payload["regimes"] = [entry.to_dict() for entry in self.regimes]
        return payload


@dataclass(frozen=True)
class BucketScheduleEntry:
    """Contiguous active-token interval sharing scope, MoE mode, and readiness.

    When multiple sweep rows share `(recommended_scope, recommended_moe_mode,
    verdict, core_support, core_ready_scope, core_blockers)` across context
    lengths, `build_bucket_schedule` coalesces them into one interval whose
    `effective_context` records the maximum context across the merged rows.
    """

    phase: Phase
    layout: str
    min_active_tokens: int
    max_active_tokens: int
    effective_context: int
    recommended_scope: FusionScope
    recommended_moe_mode: str
    max_vmem_tokens: int
    num_vmem_splits: int
    step_bound_us: float
    verdict: str
    core_support: SupportStatus = "baseline"
    core_ready_scope: FusionScope = "per_op"
    core_blockers: tuple[str, ...] = ()
    step_floor_kind: StepFloorKind = "single"

    def to_dict(self) -> dict[str, object]:
        """Serialize `BucketScheduleEntry` to a JSON-compatible dictionary."""
        payload = asdict(self)
        payload["core_blockers"] = list(self.core_blockers)
        return payload


def scope_ui_status(
    *,
    feasible: bool,
    verdict: str = "",
    hbm_fits: bool = True,
    hbm_pool_overflow: bool = False,
    max_vmem_tokens: int | None = None,
) -> ScopeUiStatus:
    """Return canonical per-scope status (`ok`, `infeasible`, `invalid_config`)."""
    if verdict.startswith("invalid_config("):
        return "invalid_config"
    if not feasible:
        return "infeasible"
    if (
        not hbm_fits
        or hbm_pool_overflow
        or (max_vmem_tokens is not None and max_vmem_tokens <= 0)
    ):
        return "overflow"
    return "ok"


@dataclass(frozen=True)
class BucketScheduleReport:
    """Offline advisory token-bucket schedule derived from a regime sweep."""

    schema: str
    consumer_status: str
    model: str
    chip: str
    default_layout: str
    vmem_budget_mib: float
    max_vmem_tokens: int
    ridge_tokens: int
    buckets: tuple[BucketScheduleEntry, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize `BucketScheduleReport` to a JSON-compatible dictionary."""
        return {
            **asdict(self),
            "buckets": [entry.to_dict() for entry in self.buckets],
        }


def opt_enum_field(
    mapping: Mapping[str, object],
    field_name: str,
    default: str,
    allowed: tuple[str, ...],
) -> str:
    """Extract an optional case-insensitive enum string field from `mapping`."""
    raw_value = mapping.get(field_name)
    if raw_value is None:
        return default
    cleaned = scalar_str(raw_value, field_name).strip().lower()
    if cleaned not in allowed:
        msg = f"Unsupported {field_name}: {raw_value!r}"
        raise errors.MegakernelConfigError(msg)
    return cleaned


def opt_int_field(mapping: Mapping[str, object], field_name: str, default: int) -> int:
    """Extract an optional strict integer field from `mapping`."""
    raw_value = mapping.get(field_name)
    return default if raw_value is None else scalar_int(raw_value, field_name)


def opt_float_field(
    mapping: Mapping[str, object], field_name: str, default: float
) -> float:
    """Extract an optional finite float field from `mapping`."""
    raw_value = mapping.get(field_name)
    return default if raw_value is None else scalar_float(raw_value, field_name)


def opt_nullable_float_field(
    mapping: Mapping[str, object], field_name: str
) -> float | None:
    """Extract an optional nullable finite float field from `mapping`."""
    raw_value = mapping.get(field_name)
    return None if raw_value is None else scalar_float(raw_value, field_name)


def opt_bool_field(
    mapping: Mapping[str, object], field_name: str, *, default: bool
) -> bool:
    """Extract an optional strict boolean field from `mapping`."""
    raw_value = mapping.get(field_name)
    return default if raw_value is None else scalar_bool(raw_value, field_name)


def _efficiency_from_mapping(payload: Mapping[str, object]) -> EfficiencySpec:
    """Parse nested `efficiency` mapping or top-level `eta_*` overrides."""
    defaults = EfficiencySpec()
    raw_efficiency = payload.get("efficiency")
    if raw_efficiency is not None:
        if conflicting := sorted(ALLOWED_EFFICIENCY_KEYS & set(payload)):
            msg = (
                "Cannot specify both 'efficiency' and top-level override(s): "
                f"{', '.join(conflicting)}"
            )
            raise errors.MegakernelConfigError(msg)
        source = optional_mapping(raw_efficiency, "efficiency")
        reject_unknown_keys(source, ALLOWED_EFFICIENCY_KEYS, "efficiency")
    else:
        source = payload
    return EfficiencySpec(
        eta_hbm=opt_float_field(source, "eta_hbm", defaults.eta_hbm),
        eta_dense=opt_float_field(source, "eta_dense", defaults.eta_dense),
        eta_moe_grouped=opt_float_field(
            source, "eta_moe_grouped", defaults.eta_moe_grouped
        ),
        eta_ici=opt_float_field(source, "eta_ici", defaults.eta_ici),
    )


def workload_spec_from_mapping(payload: Mapping[str, object]) -> WorkloadSpec:
    """Construct a validated `WorkloadSpec` from a JSON or serialized mapping."""
    if not isinstance(payload, Mapping):
        msg = f"Workload mapping must be a JSON object, got {type(payload).__name__}"
        raise errors.MegakernelConfigError(msg)
    reject_unknown_keys(payload, ALLOWED_WORKLOAD_MAPPING_KEYS, "workload")
    phase = cast(
        "Phase", opt_enum_field(payload, "phase", DEFAULT_PHASE, get_args(Phase))
    )
    defaults = WorkloadSpec(phase=phase)
    raw_tiles = payload.get("tiles")
    if raw_tiles is None:
        tiles_val: Tiles | None = None
    elif type(raw_tiles) is Tiles:
        tiles_val = raw_tiles
    else:
        msg = (
            f"WorkloadSpec.tiles must be None or Tiles, got {type(raw_tiles).__name__}"
        )
        raise errors.MegakernelConfigError(msg)
    raw_execution_mode = payload.get("execution")
    execution = (
        cast(
            "ExecutionMode",
            opt_enum_field(payload, "execution", "full", get_args(ExecutionMode)),
        )
        if raw_execution_mode is not None
        else defaults.execution
    )
    layout_execution = cast(
        "ExecutionMode",
        opt_enum_field(
            payload,
            "layout_execution",
            defaults.layout_execution,
            get_args(ExecutionMode),
        ),
    )
    raw_host_table_overrides = payload.get("host_table_hbm_overrides")
    host_table_hbm_overrides = (
        parse_host_table_hbm_overrides(
            raw_host_table_overrides, "host_table_hbm_overrides"
        )
        if raw_host_table_overrides is not None
        else defaults.host_table_hbm_overrides
    )
    raw_layout_table_overrides = payload.get("layout_host_table_hbm_overrides")
    layout_host_table_hbm_overrides = (
        parse_host_table_hbm_overrides(
            raw_layout_table_overrides, "layout_host_table_hbm_overrides"
        )
        if raw_layout_table_overrides is not None
        else defaults.layout_host_table_hbm_overrides
    )
    return WorkloadSpec(
        phase=phase,
        batch=opt_int_field(payload, "batch", defaults.batch),
        isl=opt_int_field(payload, "isl", defaults.isl),
        osl=opt_int_field(payload, "osl", defaults.osl),
        context=opt_int_field(payload, "context", defaults.context),
        prefix_hit_rate=opt_float_field(
            payload, "prefix_hit_rate", defaults.prefix_hit_rate
        ),
        spec_tokens=opt_int_field(payload, "spec_tokens", defaults.spec_tokens),
        chunk_size=opt_int_field(payload, "chunk_size", defaults.chunk_size),
        microbatches=opt_int_field(payload, "microbatches", defaults.microbatches),
        tp=opt_int_field(payload, "tp", defaults.tp),
        pp=opt_int_field(payload, "pp", defaults.pp),
        dp=opt_int_field(payload, "dp", defaults.dp),
        ep=opt_int_field(payload, "ep", defaults.ep),
        kv_split=opt_int_field(payload, "kv_split", defaults.kv_split),
        dcp=opt_int_field(payload, "dcp", defaults.dcp),
        pcp=opt_int_field(payload, "pcp", defaults.pcp),
        segment_layers=opt_int_field(
            payload, "segment_layers", defaults.segment_layers
        ),
        layer_groups=int_tuple(payload.get("layer_groups"), "layer_groups"),
        moe_mode=cast(
            "MoEMode",
            opt_enum_field(payload, "moe_mode", defaults.moe_mode, get_args(MoEMode)),
        ),
        vmem_alias=opt_bool_field(payload, "vmem_alias", default=defaults.vmem_alias),
        vmem_fit_headroom=opt_bool_field(
            payload, "vmem_fit_headroom", default=defaults.vmem_fit_headroom
        ),
        tiles=tiles_val,
        op_overhead_us=opt_float_field(
            payload, "op_overhead_us", defaults.op_overhead_us
        ),
        vmem_budget_mib=opt_nullable_float_field(payload, "vmem_budget_mib"),
        dma_buffers=opt_int_field(payload, "dma_buffers", defaults.dma_buffers),
        ring_plan=_parse_ring_plan(payload.get("ring_plan")),
        objective=cast(
            "ObjectiveMode",
            opt_enum_field(
                payload, "objective", defaults.objective, get_args(ObjectiveMode)
            ),
        ),
        hbm_utilization_cap=opt_float_field(
            payload, "hbm_utilization_cap", defaults.hbm_utilization_cap
        ),
        dispatch_regime=cast(
            "DispatchRegime",
            opt_enum_field(
                payload,
                "dispatch_regime",
                defaults.dispatch_regime,
                get_args(DispatchRegime),
            ),
        ),
        efficiency=_efficiency_from_mapping(payload),
        max_rows_per_call=opt_int_field(
            payload, "max_rows_per_call", defaults.max_rows_per_call
        ),
        host_head_per_op_us=opt_float_field(
            payload, "host_head_per_op_us", defaults.host_head_per_op_us
        ),
        host_head_fused_us=opt_float_field(
            payload, "host_head_fused_us", defaults.host_head_fused_us
        ),
        host_head_explicit=opt_bool_field(
            payload, "host_head_explicit", default=defaults.host_head_explicit
        ),
        per_op_step_us=opt_nullable_float_field(payload, "per_op_step_us"),
        step_coverage=opt_nullable_float_field(payload, "step_coverage"),
        batch_explicit=opt_bool_field(
            payload, "batch_explicit", default=defaults.batch_explicit
        ),
        moe_mode_explicit=opt_bool_field(
            payload, "moe_mode_explicit", default=defaults.moe_mode_explicit
        ),
        latent_proj_tp=opt_int_field(
            payload, "latent_proj_tp", defaults.latent_proj_tp
        ),
        execution=execution,
        host_table_hbm_overrides=host_table_hbm_overrides,
        layout_execution=layout_execution,
        layout_host_table_hbm_overrides=layout_host_table_hbm_overrides,
        kv_page_size=opt_int_field(payload, "kv_page_size", defaults.kv_page_size),
    )


def workload_spec_from_serialized(payload: Mapping[str, object]) -> WorkloadSpec:
    """Parse a regime workload serialized with effective values plus layout values.

    A field equal to its recorded layout value is treated as inherited and follows
    any layout applied later. Host-table override comparison is order-invariant via
    `dict(...)` equality, while partial overrides preserve only their explicit keys
    without baking layout defaults.
    """
    spec = workload_spec_from_mapping(payload)
    execution = None if spec.execution == spec.layout_execution else spec.execution
    if spec.host_table_hbm_overrides is not None and dict(
        spec.host_table_hbm_overrides
    ) == dict(spec.layout_host_table_hbm_overrides):
        host_table_hbm_overrides: tuple[tuple[str, bool], ...] | None = None
    else:
        host_table_hbm_overrides = spec.host_table_hbm_overrides
    return replace(
        spec,
        execution=execution,
        host_table_hbm_overrides=host_table_hbm_overrides,
    )
