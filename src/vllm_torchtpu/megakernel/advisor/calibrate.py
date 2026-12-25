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
"""Trace calibration engine for TPU megakernel advisor priors."""

from __future__ import annotations

import gzip
import importlib
import json
import logging
import math
import statistics
import sys
import zlib
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from decimal import Decimal
from math import ceil
from operator import attrgetter, itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, TypedDict, cast, get_args

from vllm_torchtpu.megakernel.core import errors

from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    COLLECTIVE_IGNORE_SUFFIXES,
    COLLECTIVE_PREFIXES,
    CONSERVED_GAP_DECIMALS,
    CONSERVED_GAP_UNIT,
    DEFAULT_CHIP,
    DEFAULT_PHASE,
    FUSED_ELIGIBLE_PHASES,
    MAX_INTRA_STEP_GAP_US,
    MAX_TRACE_BYTES,
    MEASUREMENTS_SCHEMA,
    MIN_COLLECTIVE_GROUP_SIZE,
    MIN_EVENTS_FOR_WARMUP_DROP,
    MIN_STEP_OPS_FOR_EXPLICIT_NORM,
    MIN_STEPS_FOR_WARMUP_DROP,
    MIN_WARMUP_DROP_STEPS,
    NS_PER_US,
    PS_PER_US,
    QUANTILE_DECIMALS,
    STEP_COVERAGE_BASIS,
    SUBLAYER_BOUNDARIES_PER_LAYER,
    WARMUP_OUTLIER_RATIO,
    XLA_MODULE_MARKERS,
    XPLANE_DEVICE_PLANE_PREFIX,
    XPLANE_SPARSE_FILTER,
)
from .models import ModelProfile, resolve_model_profile
from .specs import (
    VALID_SOURCE_SCOPES,
    Phase,
    as_mapping,
    as_scalar_number,
    as_sequence,
)

# Heuristic 12-layer boundary floor separating full traces from small test fixtures.
CONSERVED_TRACE_MIN_OPS = SUBLAYER_BOUNDARIES_PER_LAYER * 12
XPLANE_COMPUTE_LINES: tuple[str, ...] = ("xla ops", "async xla ops")
PERFETTO_COMPUTE_CATEGORIES: frozenset[str] = frozenset(
    {"op", "xla_op", "xla_ops", "kernel", "compute"}
)
XPLANE_ANNOTATION_LINE_MARKERS: tuple[str, ...] = (
    "name scope",
    "source code",
    "traceme",
    "framework",
)
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Protocol

    class _XStatProto(Protocol):
        """Structural protocol for an XStat protobuf message."""

        metadata_id: int
        int64_value: int
        uint64_value: int
        double_value: float
        str_value: str
        bytes_value: bytes
        ref_value: int
        WhichOneof: Callable[[str], str | None]

    class _XStatMetaProto(Protocol):
        """Structural protocol for an XStatMetadata protobuf message."""

        name: str

    class _XEventMetaProto(Protocol):
        """Structural protocol for an XEventMetadata protobuf message."""

        name: str
        display_name: str
        stats: Sequence[_XStatProto]

    class _XEventProto(Protocol):
        """Structural protocol for an XEvent protobuf message."""

        metadata_id: int
        offset_ps: int
        duration_ps: int
        stats: Sequence[_XStatProto]
        WhichOneof: Callable[[str], str | None]

    class _XLineProto(Protocol):
        """Structural protocol for an XLine protobuf message."""

        id: int
        name: str
        display_name: str
        timestamp_ns: int
        events: Sequence[_XEventProto]

    class _XPlaneProto(Protocol):
        """Structural protocol for an XPlane protobuf message."""

        id: int
        name: str
        lines: Sequence[_XLineProto]
        event_metadata: Mapping[int, _XEventMetaProto]
        stat_metadata: Mapping[int, _XStatMetaProto]

    class _XSpaceProto(Protocol):
        """Structural protocol for an XSpace protobuf message."""

        planes: Sequence[_XPlaneProto]
        ParseFromString: Callable[[bytes], int]

    class _XPlaneModuleProto(Protocol):
        """Structural protocol for the generated `xplane_pb2` module."""

        XSpace: Callable[[], _XSpaceProto]


UNLOADED_TOOL_SENTINEL: Final[object] = object()
DecodeError: Any = UNLOADED_TOOL_SENTINEL
merge_xplane: Any = UNLOADED_TOOL_SENTINEL
xplane_pb2: Any = UNLOADED_TOOL_SENTINEL


def _load_xplane_tools() -> tuple[Any, Any, type[Exception]]:
    """Lazy-load XPlane and protobuf modules on demand while preserving test patches."""
    module_ns = vars(sys.modules[__name__])
    if UNLOADED_TOOL_SENTINEL in (
        module_ns["merge_xplane"],
        module_ns["xplane_pb2"],
        module_ns["DecodeError"],
    ):
        try:
            pb_msg = importlib.import_module("google.protobuf.message")
            tools_pkg = importlib.import_module("vllm_torchtpu.tools")
            merge_xplane_mod = getattr(tools_pkg, "merge_xplane", None)
            if merge_xplane_mod is None:
                merge_xplane_mod = importlib.import_module(
                    "vllm_torchtpu.tools.merge_xplane"
                )
            xplane_pb2_mod = getattr(tools_pkg, "xplane_pb2", None)
            if xplane_pb2_mod is None:
                xplane_pb2_mod = importlib.import_module(
                    "vllm_torchtpu.tools.xplane_pb2"
                )
        except ImportError:
            defaults: tuple[tuple[str, Any], ...] = (
                ("DecodeError", ValueError),
                ("merge_xplane", None),
                ("xplane_pb2", None),
            )
        else:
            defaults = (
                ("DecodeError", pb_msg.DecodeError),
                ("merge_xplane", merge_xplane_mod),
                ("xplane_pb2", xplane_pb2_mod),
            )
        for key, value in defaults:
            if module_ns[key] is UNLOADED_TOOL_SENTINEL:
                module_ns[key] = value
    raw_err = module_ns["DecodeError"]
    decode_err: type[Exception] = (
        raw_err
        if isinstance(raw_err, type) and issubclass(raw_err, Exception)
        else ValueError
    )
    return module_ns["merge_xplane"], module_ns["xplane_pb2"], decode_err


class XPlaneToolUnavailableError(errors.MegakernelConfigError):
    """Raised when xplane tools (`merge_xplane` or `xplane_pb2`) are unavailable."""


def _validate_optional_pow2_opt(name: str, val: int | None) -> None:
    """Validate optional positive power-of-two calibration layout axis."""
    if val is not None and (type(val) is not int or val < 1 or (val & (val - 1)) != 0):
        msg = f"{name} must be a power of 2 >= 1, got {val!r}"
        raise errors.MegakernelConfigError(msg)


@dataclass(frozen=True)
class CalibrateOptions:
    """Typed calibration provenance and layer-normalization options."""

    chip: str = DEFAULT_CHIP
    model: str | None = None
    phase: Phase = DEFAULT_PHASE
    batch: int | None = None
    tp: int | None = None
    ep: int | None = None
    dp: int | None = None
    num_layers: int | None = None
    pp: int = 1
    dcp: int | None = None
    pcp: int | None = None
    scope: str | None = None

    def __post_init__(self) -> None:
        """Validate chip, model, phase, layout axes, scope, and layer bounds."""
        if not self.chip.strip():
            msg = "chip must not be empty"
            raise errors.MegakernelConfigError(msg)
        if self.model is not None and not self.model.strip():
            msg = "model must not be empty"
            raise errors.MegakernelConfigError(msg)
        if self.phase not in get_args(Phase):
            msg = f"phase must be one of {sorted(get_args(Phase))}, got {self.phase!r}"
            raise errors.MegakernelConfigError(msg)
        for name, val in (
            ("batch", self.batch),
            ("ep", self.ep),
            ("dp", self.dp),
            ("num_layers", self.num_layers),
        ):
            if val is not None and (type(val) is not int or val < 1):
                msg = f"{name} must be >= 1, got {val!r}"
                raise errors.MegakernelConfigError(msg)
        if type(self.pp) is not int or self.pp < 1:
            msg = f"pp must be >= 1, got {self.pp!r}"
            raise errors.MegakernelConfigError(msg)
        for name, val in (("tp", self.tp), ("dcp", self.dcp), ("pcp", self.pcp)):
            _validate_optional_pow2_opt(name, val)
        if self.scope is not None:
            valid_scopes = sorted(VALID_SOURCE_SCOPES - {""})
            if type(self.scope) is not str or self.scope not in valid_scopes:
                msg = f"scope must be one of {valid_scopes}, got {self.scope!r}"
                raise errors.MegakernelConfigError(msg)


class QuantileSummary(TypedDict, total=False):
    """Summary statistics (`p50`, `p90`, sample count `n`) for a latency series."""

    p50: float
    p90: float
    n: int
    step_idle_gap_us: float
    num_layers_norm: int
    unit: str


class CollectiveSummary(TypedDict):
    """Calibrated latency summary for one `(op, group_size, bytes)` bucket."""

    op: str
    group_size: int
    bytes: int
    latency_us: float
    mean_latency_us: float
    n: int


class StepCoverageSummary(TypedDict):
    """Calibrated fraction of tokens eligible for fused megakernel execution."""

    fused_eligible_fraction: float
    basis: str
    n: int


class CalibrationSourceMeta(TypedDict, total=False):
    """Provenance metadata for the input trace used during calibration."""

    kind: str
    file: str
    scope: str
    chip: str
    phase: str
    model: str
    batch: int
    tp: int
    ep: int
    dp: int
    pp: int
    dcp: int
    pcp: int
    step_unit: str


class CalibrationPayload(TypedDict, total=False):
    """Schema `advisor.measurements.v1` JSON payload returned by `calibrate_trace`."""

    schema: str
    source: CalibrationSourceMeta
    launch_gap_us: QuantileSummary
    collectives: list[CollectiveSummary]
    step_coverage: StepCoverageSummary
    step_time_us: QuantileSummary
    host_head_us: QuantileSummary
    warnings: list[str]


@dataclass(frozen=True, slots=True)
class _StepWindow:
    """Normalized execution step interval with optional token and host-head data."""

    start_us: float
    end_us: float
    duration_us: float
    phase: str | None = None
    active_tokens: int | None = None
    eligible_tokens: int | None = None
    host_head_us: float | None = None
    step_num: int | None = None


@dataclass(frozen=True, slots=True)
class _ComputeEvent:
    """Normalized compute or collective trace event scoped to a rank stream."""

    rank_key: str
    start_us: float
    end_us: float
    duration_us: float
    collective_op: str | None = None
    group_size: int | None = None
    byte_size: int = 0


@dataclass(frozen=True, slots=True)
class _ModuleWindow:
    """Raw `XLA Modules` program wrapper span on a device rank."""

    program_name: str
    start_us: float
    end_us: float


@dataclass(frozen=True, slots=True)
class _ParsedTrace:
    """Intermediate normalized representation of an XPlane or Perfetto trace."""

    kind: str
    file_label: str
    steps_by_rank: dict[str, list[_StepWindow]] = field(default_factory=dict)
    events_by_stream: dict[str, list[_ComputeEvent]] = field(default_factory=dict)
    modules_by_rank: dict[str, list[_ModuleWindow]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PlaneIngestContext:
    """Per-plane metadata maps and origin context for XPlane line ingestion."""

    rank_key: str
    origin_ns: int
    has_xla_ops_line: bool
    event_metadata: Mapping[int, _XEventMetaProto]
    stat_metadata: Mapping[int, _XStatMetaProto]
    meta_stats: Mapping[int, dict[str, object]]


def _raw_percentile(sorted_vals: Sequence[float], quantile: float) -> float:
    """Compute unrounded linear-interpolated `quantile` over sorted values."""
    if not sorted_vals:
        return 0.0
    pos = quantile * (len(sorted_vals) - 1)
    lower_idx = int(pos)
    upper_idx = min(len(sorted_vals) - 1, lower_idx + 1)
    frac = pos - lower_idx
    return sorted_vals[lower_idx] * (1.0 - frac) + sorted_vals[upper_idx] * frac


def _percentile(
    sorted_vals: Sequence[float],
    quantile: float,
    decimals: int = QUANTILE_DECIMALS,
) -> float:
    """Compute linear-interpolated `quantile` rounded to `decimals` digits."""
    return round(_raw_percentile(sorted_vals, quantile), decimals)


def _positive_percentile(
    sorted_vals: Sequence[float],
    quantile: float,
    decimals: int = QUANTILE_DECIMALS,
) -> float:
    """Round `quantile`, falling back to unrounded value if `< 0.5 ulp` rounds to 0."""
    raw_value = _raw_percentile(sorted_vals, quantile)
    rounded = round(raw_value, decimals)
    return rounded if rounded > 0.0 else raw_value


def _classify_collective(name: str) -> str | None:
    """Return canonical collective op name if `name` is a collective event."""
    normalized = name.lower().replace("_", "-")
    if any(suffix in normalized for suffix in COLLECTIVE_IGNORE_SUFFIXES):
        return None
    for prefix, canonical in COLLECTIVE_PREFIXES:
        if prefix in normalized:
            return canonical
    return None


def _is_module_wrapper(name: str, category: str, line_name: str) -> bool:
    """Return True when an event or line wraps full-step XLA modules."""
    cat_lower, line_lower = category.lower(), line_name.lower()
    return any(
        marker in line_lower or marker in cat_lower for marker in XLA_MODULE_MARKERS
    ) or name.lower().startswith("xla_module")


def _is_step_event(
    name: str, category: str, line_name: str, args: Mapping[str, object]
) -> bool:
    """Return True when an event marks a model execution step window."""
    name_lower = name.lower()
    return (
        "step" in category.lower()
        or "step" in line_name.lower()
        or name_lower.startswith("step")
        or name_lower == "model_step"
        or "step" in args
        or "step_num" in args
    )


def _int_or_none(value: object) -> int | None:
    """Convert a finite numeric or ASCII digit-string scalar (excluding bool) to int."""
    if type(value) is int:
        return value
    if (numeric := as_scalar_number(value)) is not None:
        try:
            return math.floor(numeric) if numeric < 0.0 else int(numeric)
        except (ValueError, OverflowError, ArithmeticError):
            return None
    if type(value) is str:
        stripped = value.strip()
        digits = stripped[1:] if stripped.startswith(("+", "-")) else stripped
        if digits and digits.isascii() and digits.isdigit():
            try:
                return int(stripped)
            except ValueError:
                return None
    return None


def _build_step_window(
    start_us: float, duration_us: float, args: Mapping[str, object]
) -> _StepWindow:
    """Construct a `_StepWindow` from microsecond timing and event metadata."""
    phase_raw = args.get("phase")
    step_num = _int_or_none(args.get("step_num"))
    if step_num is None:
        step_num = _int_or_none(args.get("step"))
    return _StepWindow(
        start_us=start_us,
        end_us=start_us + duration_us,
        duration_us=duration_us,
        phase=(
            stripped.lower()
            if type(phase_raw) is str and (stripped := phase_raw.strip())
            else None
        ),
        active_tokens=_int_or_none(args.get("active_tokens")),
        eligible_tokens=_int_or_none(args.get("fused_eligible_tokens")),
        step_num=step_num,
    )


def _build_compute_event(
    rank_key: str,
    start_us: float,
    duration_us: float,
    name: str,
    args: Mapping[str, object],
) -> _ComputeEvent:
    """Construct a `_ComputeEvent` from microsecond timing and event metadata."""
    group_size_raw = _int_or_none(args.get("group_size"))
    group_size = (
        None if (group_size_raw is not None and group_size_raw <= 0) else group_size_raw
    )
    raw_bytes = None
    for byte_key in (
        "bytes",
        "byte_size",
        "tensor_bytes",
        "all_reduce_bytes",
    ):
        if (candidate := args.get(byte_key)) is not None:
            raw_bytes = candidate
            break
    return _ComputeEvent(
        rank_key=rank_key,
        start_us=start_us,
        end_us=start_us + duration_us,
        duration_us=duration_us,
        collective_op=_classify_collective(name),
        group_size=group_size,
        byte_size=max(0, _int_or_none(raw_bytes) or 0),
    )


@dataclass(frozen=True, slots=True)
class _PerfettoMeta:
    """Process, thread, and compute-line metadata extracted from Perfetto `M` items."""

    process_names: Mapping[str, str]
    thread_names: Mapping[tuple[str, str], str]
    pids_with_xla_ops_line: frozenset[str]


def _is_sparse_process(proc_name: str) -> bool:
    """Return True when a Perfetto `process_name` identifies SparseCore."""
    return bool(proc_name) and XPLANE_SPARSE_FILTER in proc_name.lower()


def _is_annotation_thread(line_name: str) -> bool:
    """Return True when a thread or XLine name is an annotation-only track."""
    lowered = line_name.strip().lower()
    return bool(lowered) and any(
        marker in lowered for marker in XPLANE_ANNOTATION_LINE_MARKERS
    )


def _shift_step_origin(step: _StepWindow, delta_us: float) -> _StepWindow:
    """Shift `_StepWindow` bounds by `delta_us`."""
    return replace(
        step, start_us=step.start_us + delta_us, end_us=step.end_us + delta_us
    )


def _shift_module_origin(mod: _ModuleWindow, delta_us: float) -> _ModuleWindow:
    """Shift `_ModuleWindow` bounds by `delta_us`."""
    return replace(mod, start_us=mod.start_us + delta_us, end_us=mod.end_us + delta_us)


def _shift_host_items_for_rank[ItemT: (_StepWindow, _ModuleWindow)](
    host_entries: Sequence[tuple[str, ItemT]],
    rank_origins: Mapping[str, int],
    dev_origin: int,
    shift_item: Callable[[ItemT, float], ItemT],
) -> list[ItemT]:
    """Shift host track items to align with `dev_origin`, keeping finite spans."""
    propagated: list[ItemT] = []
    for host_rank, item in host_entries:
        delta_us = float(rank_origins.get(host_rank, 0) - dev_origin)
        if delta_us == 0.0:
            propagated.append(item)
            continue
        shifted = shift_item(item, delta_us)
        if math.isfinite(shifted.start_us) and math.isfinite(shifted.end_us):
            propagated.append(shifted)
    return propagated


def _items_overlap(
    lhs_start: float, lhs_end: float, rhs_start: float, rhs_end: float
) -> bool:
    """Return True when two microsecond intervals overlap positively."""
    return min(lhs_end, rhs_end) > max(lhs_start, rhs_start)


def _is_duplicate_host_item[ItemT: (_StepWindow, _ModuleWindow)](
    candidate: ItemT,
    existing: Sequence[ItemT],
) -> bool:
    """Return True when `candidate` from another host duplicates an accepted item."""
    for kept in existing:
        if (
            type(candidate) is _StepWindow
            and type(kept) is _StepWindow
            and candidate.phase == kept.phase
            and (
                (
                    candidate.step_num is not None
                    and kept.step_num is not None
                    and candidate.step_num == kept.step_num
                )
                or _items_overlap(
                    candidate.start_us, candidate.end_us, kept.start_us, kept.end_us
                )
            )
        ):
            return True
        if (
            type(candidate) is _ModuleWindow
            and type(kept) is _ModuleWindow
            and candidate.program_name == kept.program_name
            and _items_overlap(
                candidate.start_us, candidate.end_us, kept.start_us, kept.end_us
            )
        ):
            return True
    return False


def _count_covered_events[ItemT: (_StepWindow, _ModuleWindow)](
    items: Sequence[ItemT],
    dev_events: Sequence[_ComputeEvent],
) -> int:
    """Return how many `dev_events` midpoints fall inside any span of `items`."""
    covered = 0
    for event in dev_events:
        midpoint = event.start_us + 0.5 * event.duration_us
        if any(item.start_us <= midpoint <= item.end_us for item in items):
            covered += 1
    return covered


def _select_host_items_for_rank[ItemT: (_StepWindow, _ModuleWindow)](
    host_tracks: Sequence[tuple[str, Sequence[ItemT]]],
    rank_origins: Mapping[str, int],
    dev_origin: int,
    dev_events: Sequence[_ComputeEvent],
    shift_item: Callable[[ItemT, float], ItemT],
) -> list[ItemT]:
    """Select shifted host items for one device rank without multi-host duplication."""
    if len(host_tracks) == 1:
        host_rank, items = host_tracks[0]
        return _shift_host_items_for_rank(
            [(host_rank, item) for item in items],
            rank_origins,
            dev_origin,
            shift_item,
        )
    shifted_by_host: list[tuple[int, str, list[ItemT]]] = []
    for host_rank, items in host_tracks:
        shifted = _shift_host_items_for_rank(
            [(host_rank, item) for item in items],
            rank_origins,
            dev_origin,
            shift_item,
        )
        cov = _count_covered_events(shifted, dev_events)
        shifted_by_host.append((cov, host_rank, shifted))
    covering = [entry for entry in shifted_by_host if entry[0] > 0]
    ordered_hosts = (
        sorted(covering, key=lambda entry: (-entry[0], entry[1]))
        if covering
        else shifted_by_host
    )
    accepted: list[ItemT] = []
    for _, _, shifted in ordered_hosts:
        fresh = [
            item for item in shifted if not _is_duplicate_host_item(item, accepted)
        ]
        accepted.extend(fresh)
    return accepted


def _propagate_perfetto_host_tracks[ItemT: (_StepWindow, _ModuleWindow)](
    tracks_by_rank: dict[str, list[ItemT]],
    events_by_stream: Mapping[str, Sequence[_ComputeEvent]],
    shift_item: Callable[[ItemT, float], ItemT],
    origin_by_rank: Mapping[str, int] | None = None,
) -> None:
    """Attach host-PID wrapper or step tracks to device PIDs lacking local ones."""
    compute_ranks = {
        event.rank_key
        for stream_events in events_by_stream.values()
        for event in stream_events
    }
    if not compute_ranks:
        return
    host_tracks = [
        (rank_key, list(items))
        for rank_key, items in sorted(tracks_by_rank.items())
        if rank_key not in compute_ranks and items
    ]
    if not host_tracks:
        return
    events_by_rank: dict[str, list[_ComputeEvent]] = {}
    for stream_events in events_by_stream.values():
        for event in stream_events:
            events_by_rank.setdefault(event.rank_key, []).append(event)
    rank_origins = origin_by_rank or {}
    for dev_rank in sorted(compute_ranks):
        if not tracks_by_rank.get(dev_rank) and (
            propagated := _select_host_items_for_rank(
                host_tracks,
                rank_origins,
                rank_origins.get(dev_rank, 0),
                events_by_rank.get(dev_rank, ()),
                shift_item,
            )
        ):
            tracks_by_rank[dev_rank] = propagated
    for rank_key in list(tracks_by_rank):
        if rank_key not in compute_ranks:
            del tracks_by_rank[rank_key]


def _check_perfetto_finite_nonneg(
    value: float | Decimal, field_name: str, *, non_negative: bool
) -> float | Decimal:
    """Validate finite and optional non-negative constraint on numeric scalar."""
    if type(value) is Decimal and (value.is_nan() or value.is_infinite()):
        msg = f"Invalid Perfetto {field_name}: non-finite scalar not allowed"
        raise errors.MegakernelConfigError(msg)
    if type(value) is float and not math.isfinite(value):
        msg = f"Invalid Perfetto {field_name}: non-finite float not allowed"
        raise errors.MegakernelConfigError(msg)
    if non_negative and value < 0:
        msg = f"Invalid Perfetto {field_name}: negative duration {value}"
        raise errors.MegakernelConfigError(msg)
    return value


def _perfetto_scalar(
    raw_val: object, field_name: str, *, non_negative: bool = False
) -> float | Decimal | None:
    """Validate Perfetto numeric scalar, rejecting bool, NaN, Inf, or negative dur."""
    if raw_val is None:
        return None
    if type(raw_val) is bool:
        msg = f"Invalid Perfetto {field_name}: boolean scalar not allowed"
        raise errors.MegakernelConfigError(msg)
    if isinstance(raw_val, (Decimal, int, float)):
        return _check_perfetto_finite_nonneg(
            raw_val, field_name, non_negative=non_negative
        )
    return None


def _perfetto_num(value: object, origin_us: int | None = None) -> float | None:
    """Convert a JSON/Decimal scalar to finite float, subtracting `origin_us`."""
    if type(value) is Decimal:
        if not value.is_finite():
            return None
        converted = float(value - origin_us) if origin_us is not None else float(value)
        return converted if math.isfinite(converted) else None
    if type(value) is int:
        try:
            converted = (
                float(value - origin_us) if origin_us is not None else float(value)
            )
        except OverflowError:
            return None
        return converted if math.isfinite(converted) else None
    numeric = as_scalar_number(value)
    if numeric is None:
        return None
    converted = float(numeric - origin_us) if origin_us is not None else numeric
    return converted if math.isfinite(converted) else None


def _perfetto_axis_label(raw_value: object) -> str:
    """Normalize Perfetto `pid` or `tid` into a rank or stream key component."""
    if (parsed_int := _int_or_none(raw_value)) is not None:
        return str(parsed_int)
    if type(raw_value) is str and (stripped := raw_value.strip()):
        return stripped
    return "0"


def _read_perfetto_events(path: Path) -> tuple[Mapping[str, object], ...]:
    """Read, decompress if gzipped, and validate Perfetto trace event mappings."""
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as gz_file:
                raw_bytes = gz_file.read(MAX_TRACE_BYTES + 1)
        else:
            with path.open("rb") as raw_file:
                raw_bytes = raw_file.read(MAX_TRACE_BYTES + 1)
    except (OSError, EOFError, zlib.error) as exc:
        msg = f"Failed to read Perfetto trace {path}: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    if len(raw_bytes) > MAX_TRACE_BYTES:
        msg = f"Perfetto trace {path} exceeds maximum size of {MAX_TRACE_BYTES} bytes"
        raise errors.MegakernelConfigError(msg)
    try:
        document: object = json.loads(raw_bytes.decode("utf-8"), parse_float=Decimal)
    except (ValueError, ArithmeticError, RecursionError) as exc:
        msg = f"Failed to read Perfetto trace {path}: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    if (doc_map := as_mapping(document)) is not None:
        if "traceEvents" not in doc_map:
            msg = f"Invalid Perfetto trace in {path}: missing 'traceEvents' key"
            raise errors.MegakernelConfigError(msg)
        events_raw = doc_map["traceEvents"]
    else:
        events_raw = document
    if (event_seq := as_sequence(events_raw)) is None:
        msg = f"Invalid Perfetto trace in {path}: expected traceEvents list"
        raise errors.MegakernelConfigError(msg)
    validated_events: list[Mapping[str, object]] = []
    for item in event_seq:
        if (item_map := as_mapping(item)) is None:
            msg = f"Invalid Perfetto trace in {path}: event rows must be objects"
            raise errors.MegakernelConfigError(msg)
        validated_events.append(item_map)
    return tuple(validated_events)


def _collect_perfetto_metadata(
    raw_events: Sequence[Mapping[str, object]],
) -> _PerfettoMeta:
    """Collect `process_name` and `thread_name` metadata across Perfetto `M` items."""
    process_names: dict[str, str] = {}
    thread_names: dict[tuple[str, str], str] = {}
    for item_map in raw_events:
        if item_map.get("ph") != "M":
            continue
        meta_args = as_mapping(item_map.get("args"))
        raw_name = meta_args.get("name") if meta_args is not None else None
        if type(raw_name) is not str or not (cleaned_name := raw_name.strip()):
            continue
        pid_label = _perfetto_axis_label(item_map.get("pid"))
        meta_kind = item_map.get("name")
        if meta_kind == "process_name":
            process_names[pid_label] = cleaned_name
        elif meta_kind == "thread_name":
            tid_label = _perfetto_axis_label(item_map.get("tid"))
            thread_names[(pid_label, tid_label)] = cleaned_name
    pids_with_xla_ops = frozenset(
        pid_label
        for (pid_label, _tid), tname in thread_names.items()
        if tname.strip().lower() in XPLANE_COMPUTE_LINES
    )
    return _PerfettoMeta(
        process_names=process_names,
        thread_names=thread_names,
        pids_with_xla_ops_line=pids_with_xla_ops,
    )


def _compute_perfetto_origins(
    raw_events: Sequence[Mapping[str, object]],
    meta: _PerfettoMeta,
) -> dict[str, int]:
    """Validate Perfetto `X` scalars and compute integer microsecond origin per PID."""
    valid_ts_by_pid: dict[str, list[int]] = {}
    for item_map in raw_events:
        if item_map.get("ph") != "X":
            continue
        raw_ts = _perfetto_scalar(item_map.get("ts"), "ts")
        raw_dur = _perfetto_scalar(item_map.get("dur"), "dur", non_negative=True)
        if raw_ts is None or raw_dur is None:
            continue
        dur_us = _perfetto_num(raw_dur)
        if dur_us is None or dur_us <= 0.0 or _perfetto_num(raw_ts) is None:
            continue
        pid_label = _perfetto_axis_label(item_map.get("pid"))
        tid_label = _perfetto_axis_label(item_map.get("tid"))
        if _is_sparse_process(meta.process_names.get(pid_label, "")):
            continue
        if _is_annotation_thread(meta.thread_names.get((pid_label, tid_label), "")):
            continue
        if type(raw_ts) is int:
            valid_ts_by_pid.setdefault(pid_label, []).append(raw_ts)
        elif type(raw_ts) is Decimal and raw_ts.is_finite():
            valid_ts_by_pid.setdefault(pid_label, []).append(int(raw_ts))
    return {pid: min(ts_vals) for pid, ts_vals in valid_ts_by_pid.items()}


def _record_perfetto_item(
    item_map: Mapping[str, object],
    origin_by_pid: Mapping[str, int],
    parsed: _ParsedTrace,
    meta: _PerfettoMeta,
) -> None:
    """Record one validated Perfetto `X` event into module, step, or compute tracks."""
    if item_map.get("ph") != "X":
        return
    pid_label = _perfetto_axis_label(item_map.get("pid"))
    proc_name = meta.process_names.get(pid_label, "")
    if _is_sparse_process(proc_name):
        return
    tid_label = _perfetto_axis_label(item_map.get("tid"))
    line_name = meta.thread_names.get((pid_label, tid_label), "")
    if _is_annotation_thread(line_name):
        return
    start_us = _perfetto_num(item_map.get("ts"), origin_by_pid.get(pid_label, 0))
    duration_us = _perfetto_num(item_map.get("dur"))
    if (
        start_us is None
        or duration_us is None
        or duration_us <= 0.0
        or not math.isfinite(start_us + duration_us)
    ):
        return
    name = str(item_map.get("name", ""))
    category = str(item_map.get("cat", ""))
    raw_args = as_mapping(item_map.get("args")) or {}
    args: dict[str, object] = {
        arg_key: (
            float(arg_val)
            if type(arg_val) is Decimal and arg_val.is_finite()
            else arg_val
        )
        for arg_key, arg_val in raw_args.items()
    }
    is_host_pid = bool(proc_name) and not proc_name.startswith(
        XPLANE_DEVICE_PLANE_PREFIX
    )
    is_compute_line = line_name.strip().lower() in XPLANE_COMPUTE_LINES
    has_xla_ops_line = pid_label in meta.pids_with_xla_ops_line
    rank_key = f"pid:{pid_label}"
    if _is_module_wrapper(name, category, line_name):
        parsed.modules_by_rank.setdefault(rank_key, []).append(
            _ModuleWindow(name, start_us, start_us + duration_us)
        )
    elif (
        not is_compute_line
        and category.strip().lower() not in PERFETTO_COMPUTE_CATEGORIES
        and _is_step_event(name, category, line_name, args)
    ):
        parsed.steps_by_rank.setdefault(rank_key, []).append(
            _build_step_window(start_us, duration_us, args)
        )
    elif not is_host_pid and (not has_xla_ops_line or is_compute_line):
        stream_key = f"{rank_key}:tid:{tid_label}"
        parsed.events_by_stream.setdefault(stream_key, []).append(
            _build_compute_event(rank_key, start_us, duration_us, name, args)
        )


def _parse_perfetto_file(path: Path) -> _ParsedTrace:
    """Parse a `.json` or `.json.gz` Perfetto trace into normalized streams."""
    raw_events = _read_perfetto_events(path)
    meta = _collect_perfetto_metadata(raw_events)
    origin_by_pid = _compute_perfetto_origins(raw_events, meta)
    parsed = _ParsedTrace(kind="perfetto", file_label=path.name)
    for item_map in raw_events:
        _record_perfetto_item(item_map, origin_by_pid, parsed, meta)
    origin_by_rank = {
        f"pid:{pid}": origin_us for pid, origin_us in origin_by_pid.items()
    }
    _propagate_perfetto_host_tracks(
        parsed.steps_by_rank,
        parsed.events_by_stream,
        _shift_step_origin,
        origin_by_rank,
    )
    _propagate_perfetto_host_tracks(
        parsed.modules_by_rank,
        parsed.events_by_stream,
        _shift_module_origin,
        origin_by_rank,
    )
    return parsed


def _decode_xstat_value(
    stat: _XStatProto, stat_meta: Mapping[int, _XStatMetaProto]
) -> object | None:
    """Decode one `XStat.value` oneof member including `bytes_value` and `ref_value`."""
    decoded: object | None = None
    match stat.WhichOneof("value"):
        case "bytes_value":
            decoded = stat.bytes_value.decode("utf-8", errors="replace")
        case "ref_value":
            ref_id = int(stat.ref_value)
            ref_meta = stat_meta.get(ref_id)
            decoded = str(ref_meta.name) if ref_meta is not None else ref_id
        case "str_value":
            decoded = str(stat.str_value)
        case "double_value":
            decoded = float(stat.double_value)
        case "uint64_value":
            decoded = int(stat.uint64_value)
        case "int64_value":
            decoded = int(stat.int64_value)
        case _:
            decoded = None
    return decoded


def _extract_xstats(
    stats: Sequence[_XStatProto], stat_meta: Mapping[int, _XStatMetaProto]
) -> dict[str, object]:
    """Extract a mapping of decoded scalar stats from a repeated `XStat` sequence."""
    stats_dict: dict[str, object] = {}
    for stat in stats:
        meta_entry = stat_meta.get(stat.metadata_id)
        if (
            meta_entry is not None
            and (decoded := _decode_xstat_value(stat, stat_meta)) is not None
        ):
            stats_dict[str(meta_entry.name)] = decoded
    return stats_dict


def _ingest_xplane_line(
    line: _XLineProto,
    context: _PlaneIngestContext,
    parsed: _ParsedTrace,
) -> None:
    """Ingest all timed events on one XLine into module, step, or compute buckets."""
    line_name = str(line.name or line.display_name or "")
    line_lower = line_name.strip().lower()
    line_timestamp_ns = int(line.timestamp_ns)
    # Subtract integer per-plane origin before float conversion to prevent ULP loss.
    line_base_us = (
        float(line_timestamp_ns - context.origin_ns) / NS_PER_US
        if line_timestamp_ns > 0
        else 0.0
    )
    is_compute_line = line_lower in XPLANE_COMPUTE_LINES
    stream_key = f"{context.rank_key}:line:{int(line.id)}:{line_name}"
    for event in line.events:
        if event.WhichOneof("data") == "num_occurrences":
            continue
        duration_us = float(event.duration_ps) / PS_PER_US
        start_us = line_base_us + float(event.offset_ps) / PS_PER_US
        if (
            duration_us <= 0.0
            or not math.isfinite(start_us)
            or not math.isfinite(duration_us)
            or not math.isfinite(start_us + duration_us)
        ):
            continue
        event_meta = context.event_metadata.get(event.metadata_id)
        event_name = (
            str(event_meta.display_name or event_meta.name)
            if event_meta is not None
            else f"ev_{event.metadata_id}"
        )
        base_stats = context.meta_stats.get(event.metadata_id)
        if event.stats:
            args = dict(base_stats) if base_stats else {}
            args.update(_extract_xstats(event.stats, context.stat_metadata))
        else:
            args = base_stats or {}
        if _is_module_wrapper(event_name, "", line_name):
            parsed.modules_by_rank.setdefault(context.rank_key, []).append(
                _ModuleWindow(event_name, start_us, start_us + duration_us)
            )
        elif not is_compute_line and _is_step_event(event_name, "", line_name, args):
            parsed.steps_by_rank.setdefault(context.rank_key, []).append(
                _build_step_window(start_us, duration_us, args)
            )
        elif not context.has_xla_ops_line or is_compute_line:
            parsed.events_by_stream.setdefault(stream_key, []).append(
                _build_compute_event(
                    context.rank_key, start_us, duration_us, event_name, args
                )
            )


def _discover_xplane_files(path: Path) -> list[Path]:
    """Discover `.xplane.pb` files from a single path or profile directory."""
    if path.is_file():
        return [path]
    loaded_merge_xplane, _, _ = _load_xplane_tools()
    if loaded_merge_xplane is None:
        msg = "merge_xplane or xplane_pb2 tool not available"
        raise XPlaneToolUnavailableError(msg)
    sessions = loaded_merge_xplane.discover_sessions([str(path)])
    if len(sessions) > 1:
        dirs = ", ".join(str(session.directory) for session in sessions)
        msg = (
            f"Multiple XPlane sessions found under {path} ({dirs}); "
            "pass a single session directory"
        )
        raise errors.MegakernelConfigError(msg)
    if len(sessions) == 1:
        return [Path(capture.path) for capture in sessions[0].captures]
    return []


def _parse_xplane_target(path: Path) -> _ParsedTrace:
    """Parse one or more `.xplane.pb` files via streaming per-plane origin."""
    _, loaded_xplane_pb2, decode_err = _load_xplane_tools()
    if loaded_xplane_pb2 is None:
        msg = (
            "XPlane parsing requires vllm_torchtpu.tools.xplane_pb2, "
            "which could not be loaded"
        )
        raise XPlaneToolUnavailableError(msg)
    xplane_pb2_module = cast("_XPlaneModuleProto", loaded_xplane_pb2)
    files = _discover_xplane_files(path)
    if not files:
        msg = f"No .xplane.pb files found under {path}"
        raise errors.MegakernelConfigError(msg)

    parsed = _ParsedTrace(kind="xplane", file_label=path.name)
    for file_index, xplane_path in enumerate(files):
        space = xplane_pb2_module.XSpace()
        try:
            file_size = xplane_path.stat().st_size
            if file_size > MAX_TRACE_BYTES:
                msg = (
                    f"XPlane trace {xplane_path} ({file_size} bytes) exceeds "
                    f"maximum size ({MAX_TRACE_BYTES} bytes)"
                )
                raise errors.MegakernelConfigError(msg)
            raw_xplane = xplane_path.read_bytes()
            if not raw_xplane:
                msg = f"Empty XPlane trace file: {xplane_path}"
                raise errors.MegakernelConfigError(msg)
            space.ParseFromString(raw_xplane)
        except (OSError, decode_err) as exc:
            msg = f"Failed to parse XPlane trace {xplane_path}: {exc}"
            raise errors.MegakernelConfigError(msg) from exc
        for plane in space.planes:
            plane_name = str(plane.name)
            if (
                not plane_name.startswith(XPLANE_DEVICE_PLANE_PREFIX)
                or XPLANE_SPARSE_FILTER in plane_name.lower()
            ):
                continue
            active_lines = [
                line
                for line in plane.lines
                if not _is_annotation_thread(str(line.name or line.display_name or ""))
            ]
            positive_timestamps_ns = [
                int(line.timestamp_ns)
                for line in active_lines
                if line.events and int(line.timestamp_ns) > 0
            ]
            has_xla_ops_line = any(
                str(line.name or line.display_name or "").strip().lower()
                in XPLANE_COMPUTE_LINES
                for line in active_lines
            )
            event_metadata = dict(plane.event_metadata.items())
            stat_metadata = dict(plane.stat_metadata.items())
            meta_stats = {
                meta_id: _extract_xstats(meta_entry.stats, stat_metadata)
                for meta_id, meta_entry in event_metadata.items()
                if meta_entry.stats
            }
            context = _PlaneIngestContext(
                rank_key=f"file:{file_index}:plane:{plane.id}:{plane_name}",
                origin_ns=min(positive_timestamps_ns, default=0),
                has_xla_ops_line=has_xla_ops_line,
                event_metadata=event_metadata,
                stat_metadata=stat_metadata,
                meta_stats=meta_stats,
            )
            for line in active_lines:
                _ingest_xplane_line(line, context, parsed)
    return parsed


def _deduplicate_nested_steps(steps: Sequence[_StepWindow]) -> list[_StepWindow]:
    """Drop step windows wholly contained inside an outer step window on a rank."""
    ordered = sorted(steps, key=lambda step: (step.start_us, -step.duration_us))
    kept: list[_StepWindow] = []
    max_end_us = float("-inf")
    for step_window in ordered:
        if step_window.end_us <= max_end_us:
            continue
        kept.append(step_window)
        max_end_us = step_window.end_us
    return kept


def _steady_state_steps(steps: Sequence[_StepWindow]) -> list[_StepWindow]:
    """Sort step windows and drop compilation/warmup step 0 under both thresholds."""
    ordered = sorted(steps, key=attrgetter("start_us"))
    if len(ordered) >= MIN_WARMUP_DROP_STEPS:
        min_steady_duration_us = min(step.duration_us for step in ordered[1:])
        if (
            ordered[0].duration_us > WARMUP_OUTLIER_RATIO * min_steady_duration_us
            or len(ordered) >= MIN_STEPS_FOR_WARMUP_DROP
        ):
            return ordered[1:]
    return ordered


def _steady_state_steps_by_phase(steps: Sequence[_StepWindow]) -> list[_StepWindow]:
    """Deduplicate nested step windows and drop warmup independently per phase."""
    deduped = _deduplicate_nested_steps(steps)
    by_phase: dict[str, list[_StepWindow]] = {}
    for step_window in deduped:
        by_phase.setdefault(step_window.phase or "", []).append(step_window)
    steady: list[_StepWindow] = []
    for bucket_steps in by_phase.values():
        steady.extend(_steady_state_steps(bucket_steps))
    return sorted(steady, key=attrgetter("start_us"))


def _events_overlapping_window(
    events: Sequence[_ComputeEvent],
    window: _StepWindow,
) -> list[tuple[int, _ComputeEvent]]:
    """Return `(index, event)` pairs overlapping half-open `window` intervals."""
    return [
        (idx, event)
        for idx, event in enumerate(events)
        if event.end_us > window.start_us and event.start_us < window.end_us
    ]


def _scan_event_window(
    window_events: Sequence[tuple[int, _ComputeEvent]],
    seen_event_indices: set[int],
    seen_gap_spans: set[tuple[float, float]],
) -> tuple[list[float], list[_ComputeEvent]]:
    """Collect deduplicated positive gaps via `max_end_us` and collectives."""
    gaps: list[float] = []
    collectives: list[_ComputeEvent] = []
    max_end_us: float | None = None
    for event_idx, current_event in window_events:
        if (
            current_event.collective_op is not None
            and event_idx not in seen_event_indices
        ):
            collectives.append(current_event)
        seen_event_indices.add(event_idx)
        if max_end_us is not None:
            gap_us = current_event.start_us - max_end_us
            gap_span = (max_end_us, current_event.start_us)
            if 0.0 < gap_us <= MAX_INTRA_STEP_GAP_US and gap_span not in seen_gap_spans:
                gaps.append(gap_us)
                seen_gap_spans.add(gap_span)
            max_end_us = max(max_end_us, current_event.end_us)
        else:
            max_end_us = current_event.end_us
    return gaps, collectives


def _collect_stream_gaps_and_collectives(
    stream_events: Sequence[_ComputeEvent],
    steady_steps: Sequence[_StepWindow],
) -> tuple[list[float], list[_ComputeEvent]]:
    """Extract intra-step positive launch gaps and steady-state collective events."""
    ordered = sorted(stream_events, key=attrgetter("start_us"))
    if steady_steps:
        gaps: list[float] = []
        collectives: list[_ComputeEvent] = []
        seen_event_indices: set[int] = set()
        seen_gap_spans: set[tuple[float, float]] = set()
        for step_window in sorted(steady_steps, key=attrgetter("start_us")):
            window_events = _events_overlapping_window(ordered, step_window)
            window_gaps, window_collectives = _scan_event_window(
                window_events, seen_event_indices, seen_gap_spans
            )
            gaps.extend(window_gaps)
            collectives.extend(window_collectives)
        return gaps, collectives

    trimmed = ordered[1:] if len(ordered) >= MIN_EVENTS_FOR_WARMUP_DROP else ordered
    # No step window: the gaps between device events are not launch gaps.
    return [], [event for event in trimmed if event.collective_op is not None]


def _summarize_collectives(
    collectives: Sequence[_ComputeEvent],
    default_group_size: int | None = None,
) -> tuple[list[CollectiveSummary], list[str]]:
    """Group collectives by `(op, group_size, bytes)` and return warnings."""
    buckets: dict[tuple[str, int, int], list[float]] = {}
    dropped_missing_group = 0
    for event in collectives:
        group_size = (
            event.group_size if event.group_size is not None else default_group_size
        )
        if event.collective_op is None:
            continue
        if group_size is None:
            dropped_missing_group += 1
            continue
        if group_size < MIN_COLLECTIVE_GROUP_SIZE:
            continue
        buckets.setdefault(
            (event.collective_op, group_size, event.byte_size), []
        ).append(event.duration_us)

    warnings: list[str] = []
    if dropped_missing_group > 0:
        warn_msg = (
            f"Dropped {dropped_missing_group} collective event(s) with unresolved "
            "group_size; pass --tp or CalibrateOptions(tp=...) to include them."
        )
        logger.warning("%s", warn_msg)
        warnings.append(warn_msg)

    summaries: list[CollectiveSummary] = []
    for (op_name, group_size, num_bytes), durations in sorted(buckets.items()):
        sorted_durations = sorted(d for d in durations if math.isfinite(d))
        if not sorted_durations:
            continue
        mean_latency = round(statistics.fmean(sorted_durations), QUANTILE_DECIMALS)
        p50_latency = _percentile(sorted_durations, 0.5)
        if not (math.isfinite(mean_latency) and math.isfinite(p50_latency)):
            msg = f"Non-finite collective latency statistics for {op_name}"
            raise errors.MegakernelConfigError(msg)
        summaries.append(
            {
                "op": op_name,
                "group_size": group_size,
                "bytes": num_bytes,
                "latency_us": p50_latency,
                "mean_latency_us": mean_latency,
                "n": len(sorted_durations),
            }
        )
    return summaries, warnings


def _summarize_step_coverage(
    steady_steps: Sequence[_StepWindow],
) -> StepCoverageSummary | None:
    """Compute validated `step_coverage`, returning `None` when absent or zero.

    Token-bearing-only traces compute the active-token-weighted fraction
    `sum(eligible) / sum(active)`. Traces that mix in phase-only steps (without
    token counts) fall back to the unweighted mean across all annotated step
    fractions so every annotated step carries equal weight.
    """
    token_active = 0
    token_eligible = 0
    token_fractions: list[float] = []
    phase_fractions: list[float] = []
    for step_window in steady_steps:
        active, eligible = step_window.active_tokens, step_window.eligible_tokens
        if (
            (active is not None and active < 0)
            or (eligible is not None and eligible < 0)
            or (active is not None and eligible is not None and eligible > active)
        ):
            msg = (
                "Invalid step token counts: "
                f"active_tokens={active}, fused_eligible_tokens={eligible}"
            )
            raise errors.MegakernelConfigError(msg)
        if active is not None and eligible is not None:
            if active > 0:
                token_active += active
                token_eligible += eligible
                token_fractions.append(eligible / active)
        elif step_window.phase is not None:
            phase_fractions.append(
                1.0 if step_window.phase in FUSED_ELIGIBLE_PHASES else 0.0
            )
    meta_count = len(token_fractions) + len(phase_fractions)
    if meta_count == 0:
        return None
    fraction = (
        token_eligible / token_active
        if token_fractions and not phase_fractions
        else sum([*token_fractions, *phase_fractions]) / meta_count
    )
    if fraction <= 0.0:
        return None
    rounded = round(fraction, QUANTILE_DECIMALS)
    return {
        "fused_eligible_fraction": rounded if rounded > 0.0 else fraction,
        "basis": STEP_COVERAGE_BASIS,
        "n": meta_count,
    }


def validate_trace_path(trace_path: str | Path, *, flag_label: bool = False) -> Path:
    """Validate and convert `trace_path`, rejecting empty strings."""
    if isinstance(trace_path, str):
        stripped = trace_path.strip()
        if not stripped:
            prefix = "--trace path" if flag_label else "Trace path"
            msg = f"{prefix} must not be empty"
            raise errors.MegakernelConfigError(msg)
        return Path(stripped)
    return trace_path


def validate_out_path(
    out_path: str | Path | None, *, flag_label: bool = False
) -> Path | None:
    """Validate optional `out_path` upfront, rejecting empty strings, `-`, and dirs."""
    if out_path is None:
        return None
    empty_prefix = "--out" if flag_label else "Output path"
    dir_prefix = "--out path" if flag_label else "Output path"
    if isinstance(out_path, str):
        stripped = out_path.strip()
        if not stripped or stripped == "-":
            msg = f"{empty_prefix} must be a non-empty file path"
            raise errors.MegakernelConfigError(msg)
        dest = Path(stripped)
    else:
        dest = out_path
        if dest == Path("-"):
            msg = f"{empty_prefix} must be a non-empty file path"
            raise errors.MegakernelConfigError(msg)
    if dest.is_dir():
        msg = f"{dir_prefix} is a directory: {out_path!r}"
        raise errors.MegakernelConfigError(msg)
    return dest


def validate_calibrate_text_arg(value: str, flag_name: str) -> str:
    """Validate a required non-empty CLI/API string option and return it stripped."""
    stripped = value.strip()
    if not stripped:
        msg = f"{flag_name} must not be empty"
        raise errors.MegakernelConfigError(msg)
    return stripped


def _load_parsed_trace(trace_path: str | Path) -> _ParsedTrace:
    """Validate `trace_path` and dispatch to the XPlane or Perfetto parser."""
    path = validate_trace_path(trace_path)
    if not path.exists():
        msg = f"Missing trace path: {path}"
        raise errors.MegakernelConfigError(msg)
    if path.is_dir() or path.name.endswith(".xplane.pb"):
        return _parse_xplane_target(path)
    if path.name.endswith((".json", ".json.gz")):
        return _parse_perfetto_file(path)
    msg = f"Unsupported trace format: {path.name}"
    raise errors.MegakernelConfigError(msg)


def _build_source_meta(
    parsed: _ParsedTrace,
    options: CalibrateOptions,
    chip_spec: ChipSpec,
    model_profile: ModelProfile | None,
) -> CalibrationSourceMeta:
    """Assemble provenance metadata for the calibrated output payload."""
    source_meta: CalibrationSourceMeta = {
        "kind": parsed.kind,
        "file": parsed.file_label,
        "chip": chip_spec.name,
        "phase": options.phase,
    }
    if model_profile is not None:
        source_meta["model"] = model_profile.name
    if options.scope is not None:
        source_meta["scope"] = options.scope
    if options.batch is not None:
        source_meta["batch"] = options.batch
    if options.tp is not None:
        source_meta["tp"] = options.tp
    if options.ep is not None:
        source_meta["ep"] = options.ep
    if options.dp is not None:
        source_meta["dp"] = options.dp
    if options.pp > 1:
        source_meta["pp"] = options.pp
        source_meta["step_unit"] = "per_stage"
    if options.dcp is not None:
        source_meta["dcp"] = options.dcp
    if options.pcp is not None:
        source_meta["pcp"] = options.pcp
    return source_meta


def _merged_busy_duration_us(intervals: Sequence[tuple[float, float]]) -> float:
    """Compute union duration across sorted or overlapping `(start, end)` spans."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=itemgetter(0))
    current_start_us, current_end_us = ordered[0]
    total_duration_us = 0.0
    for start_us, end_us in ordered[1:]:
        if start_us <= current_end_us:
            current_end_us = max(current_end_us, end_us)
        else:
            total_duration_us += current_end_us - current_start_us
            current_start_us, current_end_us = start_us, end_us
    return total_duration_us + (current_end_us - current_start_us)


def _group_events_by_rank(
    events_by_stream: Mapping[str, Sequence[_ComputeEvent]],
) -> dict[str, list[_ComputeEvent]]:
    """Aggregate stream-scoped compute events into sorted per-rank lists."""
    events_by_rank: dict[str, list[_ComputeEvent]] = {}
    for stream_events in events_by_stream.values():
        for event in stream_events:
            events_by_rank.setdefault(event.rank_key, []).append(event)
    for rank_events in events_by_rank.values():
        rank_events.sort(key=attrgetter("start_us"))
    return events_by_rank


def _collect_step_idle_gaps(
    events_by_rank: Mapping[str, Sequence[_ComputeEvent]],
    eval_steps_by_rank: Mapping[str, Sequence[_StepWindow]],
) -> tuple[list[float], int]:
    """Measure interval-merged per-step idle gaps and max step op count."""
    step_idle_gaps_us: list[float] = []
    max_step_ops = 0
    for rank_key in sorted(eval_steps_by_rank):
        rank_events = events_by_rank.get(rank_key, ())
        for step_window in eval_steps_by_rank[rank_key]:
            clipped = [
                (
                    max(step_window.start_us, event.start_us),
                    min(step_window.end_us, event.end_us),
                )
                for _, event in _events_overlapping_window(rank_events, step_window)
            ]
            max_step_ops = max(max_step_ops, len(clipped))
            if clipped:
                active_span_us = max(end for _, end in clipped) - min(
                    start for start, _ in clipped
                )
                step_idle_gaps_us.append(
                    max(0.0, active_span_us - _merged_busy_duration_us(clipped))
                )
    return step_idle_gaps_us, max_step_ops


def _compute_conserved_launch_gap(
    parsed: _ParsedTrace,
    events_by_rank: Mapping[str, Sequence[_ComputeEvent]],
    eval_steps_by_rank: Mapping[str, Sequence[_StepWindow]],
    norm_layers: int | None,
) -> QuantileSummary | None:
    """Normalize interval-merged step idle time by `2 * norm_layers` boundaries."""
    step_idle_gaps_us, max_step_ops = _collect_step_idle_gaps(
        events_by_rank, eval_steps_by_rank
    )
    boundaries = (
        SUBLAYER_BOUNDARIES_PER_LAYER * norm_layers if norm_layers is not None else None
    )
    op_floor = (
        min(CONSERVED_TRACE_MIN_OPS, boundaries)
        if boundaries is not None
        else CONSERVED_TRACE_MIN_OPS
    )
    is_conserved = bool(step_idle_gaps_us) and (
        (
            bool(parsed.modules_by_rank)
            and max_step_ops >= MIN_STEP_OPS_FOR_EXPLICIT_NORM
        )
        or max_step_ops >= op_floor
    )
    if not is_conserved:
        return None
    if norm_layers is None or boundaries is None:
        msg = (
            "Conserved sublayer-boundary launch gap normalization requires "
            "--model or --num-layers (no layer-count default is assumed)"
        )
        raise errors.MegakernelConfigError(msg)
    sorted_idles = sorted(step_idle_gaps_us)
    p50_idle = _percentile(sorted_idles, 0.5, CONSERVED_GAP_DECIMALS)
    p90_idle = _percentile(sorted_idles, 0.9, CONSERVED_GAP_DECIMALS)
    return {
        "p50": round(p50_idle / boundaries, CONSERVED_GAP_DECIMALS),
        "p90": round(p90_idle / boundaries, CONSERVED_GAP_DECIMALS),
        "n": len(sorted_idles),
        "step_idle_gap_us": round(p50_idle, QUANTILE_DECIMALS),
        "num_layers_norm": norm_layers,
        "unit": CONSERVED_GAP_UNIT,
    }


def _filter_phase_steps(
    steady_by_rank: Mapping[str, list[_StepWindow]],
    phase: str,
) -> tuple[dict[str, list[_StepWindow]], list[_StepWindow]]:
    """Filter steady-state step windows by requested serving phase."""
    if phase == "mixed":
        all_steps = [
            step_window
            for rank_key in sorted(steady_by_rank)
            for step_window in steady_by_rank[rank_key]
        ]
        return {
            rank_key: list(steps) for rank_key, steps in steady_by_rank.items()
        }, all_steps

    allowed = (phase,)
    filtered = {
        rank_key: [
            step_window
            for step_window in steps
            if step_window.phase is None or step_window.phase in allowed
        ]
        for rank_key, steps in steady_by_rank.items()
    }
    matched = [step_window for steps in filtered.values() for step_window in steps]
    if not matched and any(steady_by_rank.values()):
        found_phases = {
            step_window.phase
            for steps in steady_by_rank.values()
            for step_window in steps
            if step_window.phase is not None
        }
        msg = (
            f"No steps match requested phase '{phase}'; found phases: "
            f"{sorted(found_phases)}"
        )
        raise errors.MegakernelConfigError(msg)
    return filtered, matched


def _compute_launch_gap_and_collectives(
    parsed: _ParsedTrace,
    events_by_rank: Mapping[str, Sequence[_ComputeEvent]],
    eval_steps_by_rank: Mapping[str, Sequence[_StepWindow]],
    norm_layers: int | None,
) -> tuple[QuantileSummary | None, list[_ComputeEvent]]:
    """Collect intra-step gaps and collectives and compute launch gap summary."""
    all_gaps: list[float] = []
    all_collectives: list[_ComputeEvent] = []
    for stream_key in sorted(parsed.events_by_stream):
        stream_events = parsed.events_by_stream[stream_key]
        if not stream_events:
            continue
        rank_key = stream_events[0].rank_key
        if eval_steps_by_rank and not eval_steps_by_rank.get(rank_key):
            continue
        gaps, collectives = _collect_stream_gaps_and_collectives(
            stream_events, eval_steps_by_rank.get(rank_key, ())
        )
        all_gaps.extend(gaps)
        all_collectives.extend(collectives)

    conserved_gap = _compute_conserved_launch_gap(
        parsed,
        events_by_rank,
        eval_steps_by_rank,
        norm_layers,
    )
    if conserved_gap is not None:
        return conserved_gap, all_collectives
    sorted_gaps = sorted(all_gaps)
    if not sorted_gaps:
        return None, all_collectives
    return {
        "p50": _percentile(sorted_gaps, 0.5),
        "p90": _percentile(sorted_gaps, 0.9),
        "n": len(sorted_gaps),
    }, all_collectives


def _trim_module_window(
    module_window: _ModuleWindow,
    rank_events: Sequence[_ComputeEvent],
    starts: Sequence[float],
) -> _StepWindow | None:
    """Trim one XLA Modules wrapper to its inner device ops and record host head."""
    start_idx = bisect_left(starts, module_window.start_us)
    end_idx = bisect_left(starts, module_window.end_us)
    if start_idx >= end_idx:
        return None
    first_op_start_us = rank_events[start_idx].start_us
    last_op_end_us = min(
        module_window.end_us,
        max(event.end_us for event in rank_events[start_idx:end_idx]),
    )
    if last_op_end_us <= first_op_start_us:
        return None
    return _StepWindow(
        start_us=first_op_start_us,
        end_us=last_op_end_us,
        duration_us=last_op_end_us - first_op_start_us,
        host_head_us=max(0.0, first_op_start_us - module_window.start_us),
    )


def _trim_rank_module_programs(
    module_windows: Sequence[_ModuleWindow],
    rank_events: Sequence[_ComputeEvent],
) -> list[_StepWindow]:
    """Select the primary XLA Modules program by steady duration and trim to ops."""
    if not module_windows or not rank_events:
        return []
    starts = [event.start_us for event in rank_events]
    by_program: dict[str, list[_StepWindow]] = {}
    for module_window in module_windows:
        if (
            trimmed := _trim_module_window(module_window, rank_events, starts)
        ) is not None:
            by_program.setdefault(module_window.program_name, []).append(trimmed)
    if not by_program:
        return []

    def _program_key(item: tuple[str, list[_StepWindow]]) -> tuple[float, str]:
        """Rank programs by descending steady-state duration, then name."""
        program_name, windows = item
        steady = _steady_state_steps(windows)
        return (-sum(window.duration_us for window in steady), program_name)

    return sorted(
        min(by_program.items(), key=_program_key)[1], key=attrgetter("start_us")
    )


def _collect_eval_host_heads(
    parsed: _ParsedTrace,
    eval_steps_by_rank: Mapping[str, Sequence[_StepWindow]],
    events_by_rank: Mapping[str, Sequence[_ComputeEvent]],
) -> QuantileSummary | None:
    """Summarize pre-first-op host heads aligned to surviving phase steps."""
    steady_heads: list[float] = []
    for rank_key, eval_steps in sorted(eval_steps_by_rank.items()):
        if not eval_steps:
            continue
        embedded = [
            step.host_head_us for step in eval_steps if step.host_head_us is not None
        ]
        if embedded:
            steady_heads.extend(embedded)
            continue
        module_windows = parsed.modules_by_rank.get(rank_key)
        rank_events = events_by_rank.get(rank_key, ())
        if not module_windows or not rank_events:
            continue
        starts = [event.start_us for event in rank_events]
        trimmed_windows = [
            trimmed
            for module_window in module_windows
            if (trimmed := _trim_module_window(module_window, rank_events, starts))
            is not None
        ]
        for step_window in eval_steps:
            overlapping = [
                (
                    min(step_window.end_us, module_window.end_us)
                    - max(step_window.start_us, module_window.start_us),
                    module_window.host_head_us,
                )
                for module_window in trimmed_windows
                if module_window.host_head_us is not None
            ]
            best_overlap, best_head = max(overlapping, default=(0.0, None))
            if best_overlap > 0.0 and best_head is not None:
                steady_heads.append(best_head)
    if not steady_heads:
        return None
    sorted_heads = sorted(steady_heads)
    return {
        "p50": _percentile(sorted_heads, 0.5),
        "p90": _percentile(sorted_heads, 0.9),
        "n": len(sorted_heads),
    }


def _resolve_optional_model_profile(model_arg: str | None) -> ModelProfile | None:
    """Resolve optional calibration `--model`, preserving typed config errors."""
    if model_arg is None:
        return None
    try:
        return resolve_model_profile(model_arg)
    except errors.MegakernelConfigError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        msg = f"Failed to resolve model {model_arg!r}: {exc}"
        raise errors.MegakernelConfigError(msg) from exc


def _resolve_norm_layers(
    options: CalibrateOptions, model_profile: ModelProfile | None
) -> int | None:
    """Validate PP/layer bounds against `model_profile` and return layer norm."""
    if model_profile is not None:
        if options.pp > model_profile.num_layers:
            msg = (
                f"pp ({options.pp}) exceeds model "
                f"num_layers ({model_profile.num_layers})"
            )
            raise errors.MegakernelConfigError(msg)
        if (
            options.num_layers is not None
            and options.num_layers > model_profile.num_layers
        ):
            msg = (
                f"num_layers ({options.num_layers}) exceeds model "
                f"num_layers ({model_profile.num_layers})"
            )
            raise errors.MegakernelConfigError(msg)
    if options.num_layers is not None:
        return options.num_layers
    return (
        ceil(model_profile.num_layers / options.pp)
        if model_profile is not None
        else None
    )


def _attach_optional_summaries(
    payload: CalibrationPayload,
    options: CalibrateOptions,
    steady_by_rank: Mapping[str, Sequence[_StepWindow]],
    eval_steady_steps: Sequence[_StepWindow],
    launch_gap: QuantileSummary | None,
) -> None:
    """Populate optional `launch_gap_us`, `step_coverage`, and `step_time_us`."""
    if launch_gap is not None:
        payload["launch_gap_us"] = launch_gap
    coverage_steps = (
        eval_steady_steps
        if options.phase == "prefill"
        else [
            step_window
            for rank_key in sorted(steady_by_rank)
            for step_window in steady_by_rank[rank_key]
        ]
    )
    if (step_coverage := _summarize_step_coverage(coverage_steps)) is not None:
        payload["step_coverage"] = step_coverage
    if eval_steady_steps:
        step_durations = sorted(step.duration_us for step in eval_steady_steps)
        payload["step_time_us"] = {
            "p50": _positive_percentile(step_durations, 0.5),
            "p90": _positive_percentile(step_durations, 0.9),
            "n": len(step_durations),
        }


def calibrate_trace(
    trace_path: str | Path,
    out_path: str | Path | None = None,
    *,
    options: CalibrateOptions | None = None,
) -> CalibrationPayload:
    """Calibrate advisor priors from an XPlane or Perfetto trace file or directory.

    Returns:
        Validated `advisor.measurements.v1` dictionary (`CalibrationPayload`).
    """
    calibration_options = options or CalibrateOptions()
    chip_spec = resolve_chip_spec(calibration_options.chip)
    model_profile = _resolve_optional_model_profile(calibration_options.model)
    validated_trace_path = validate_trace_path(trace_path)
    dest = validate_out_path(out_path)
    norm_layers = _resolve_norm_layers(calibration_options, model_profile)
    parsed = _load_parsed_trace(validated_trace_path)
    events_by_rank = _group_events_by_rank(parsed.events_by_stream)
    for rank_key, module_windows in sorted(parsed.modules_by_rank.items()):
        if not parsed.steps_by_rank.get(rank_key) and (
            trimmed := _trim_rank_module_programs(
                module_windows, events_by_rank.get(rank_key, ())
            )
        ):
            parsed.steps_by_rank[rank_key] = trimmed
    steady_by_rank = {
        rank_key: _steady_state_steps_by_phase(steps)
        for rank_key, steps in parsed.steps_by_rank.items()
    }
    eval_steps_by_rank, eval_steady_steps = _filter_phase_steps(
        steady_by_rank, calibration_options.phase
    )
    launch_gap, all_collectives = _compute_launch_gap_and_collectives(
        parsed,
        events_by_rank,
        eval_steps_by_rank,
        norm_layers,
    )
    collectives, warnings = _summarize_collectives(
        all_collectives, calibration_options.tp
    )
    payload: CalibrationPayload = {
        "schema": MEASUREMENTS_SCHEMA,
        "source": _build_source_meta(
            parsed, calibration_options, chip_spec, model_profile
        ),
        "collectives": collectives,
    }
    if warnings:
        payload["warnings"] = warnings
    _attach_optional_summaries(
        payload, calibration_options, steady_by_rank, eval_steady_steps, launch_gap
    )
    if (
        host_head := _collect_eval_host_heads(
            parsed, eval_steps_by_rank, events_by_rank
        )
    ) is not None:
        payload["host_head_us"] = host_head
    try:
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except ValueError as exc:
        msg = f"Calibrated measurements contain non-finite JSON values: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(serialized, encoding="utf-8")
    return payload
