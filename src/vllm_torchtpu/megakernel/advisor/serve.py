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
"""Loopback-only stdlib HTTP server backing the interactive Fusion Workbench."""

from __future__ import annotations

import base64
import binascii
import json
import math
import socket
import sys
import tempfile
import threading
import webbrowser
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args

from vllm_torchtpu.megakernel.core import errors

from . import models
from .calibrate import CalibrateOptions, calibrate_trace
from .chips import ChipSpec, resolve_chip_spec
from .constants import DEFAULT_CHIP, DEFAULT_PHASE, MAX_TRACE_BYTES, MEASUREMENTS_SCHEMA
from .models import (
    ModelProfile,
    ParallelLayout,
    canonicalize_model_name,
    resolve_model_profile,
)
from .regimes import (
    PhaseMapOptions,
    RegimeSweepOptions,
    advise_regimes,
    build_phase_map_payload,
    sweep_reference_workload,
)
from .specs import (
    VALID_SOURCE_SCOPES,
    WORKLOAD_MESH_AXES,
    MeasurementsData,
    Phase,
    WorkloadSpec,
    as_mapping,
    effective_dcp,
    effective_pcp,
    effective_tp,
    load_measurements,
    load_strict_json,
    opt_enum_field,
    reject_unknown_keys,
    workload_server_field_groups,
    workload_spec_from_mapping,
)
from .workbench import (
    build_regime_evals,
    calibrated_source_label,
    evaluate_workbench_payload,
    extract_advisor_body_html,
    mesh_tuple,
    render_workbench_html,
    resolve_unoverridden_phase_layout,
    serialize_workbench_regimes,
)

if TYPE_CHECKING:
    from .specs import AdvisorSweepReport, ParallelismRecommendation

__all__ = [
    "ALLOWED_CALIBRATE_KEYS",
    "DEFAULT_SERVE_HOST",
    "DEFAULT_SERVE_MODEL",
    "DEFAULT_SERVE_PORT",
    "LOOPBACK_HOSTS",
    "MAX_JSON_BODY_BYTES",
    "MAX_TCP_PORT",
    "MAX_TRACE_UPLOAD_BYTES",
    "MAX_TRACE_UPLOAD_JSON_BODY_BYTES",
    "WorkbenchServerOptions",
    "create_workbench_server",
    "run_workbench_server",
    "validate_loopback_host",
]

DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8765
DEFAULT_SERVE_MODEL = "qwen3.5-397b"
MAX_TCP_PORT = 65535
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
MAX_TRACE_UPLOAD_BYTES = MAX_TRACE_BYTES
MAX_TRACE_UPLOAD_JSON_BODY_BYTES = (MAX_TRACE_UPLOAD_BYTES * 4) // 3 + 65536
ALLOWED_UPLOAD_SUFFIXES: tuple[str, ...] = (".json", ".json.gz", ".xplane.pb")
ALLOWED_CALIBRATE_KEYS: frozenset[str] = frozenset(
    {
        "filename",
        "content_base64",
        "pp",
        "phase",
        "batch",
        "tp",
        "ep",
        "dp",
        "dcp",
        "pcp",
        "scope",
    }
)


@dataclass(frozen=True)
class _CalibrateSourceOverrides:
    """Optional trace-source workload metadata supplied to `/api/calibrate`."""

    pp: int | None = None
    phase: Phase | None = None
    batch: int | None = None
    tp: int | None = None
    ep: int | None = None
    dp: int | None = None
    dcp: int | None = None
    pcp: int | None = None
    scope: str | None = None


@dataclass(frozen=True)
class WorkbenchServerOptions:
    """Configuration options for running the loopback workbench HTTP server."""

    host: str = DEFAULT_SERVE_HOST
    port: int = DEFAULT_SERVE_PORT
    measurements: str | Path | MeasurementsData | None = None
    open_browser: bool = False
    pp: int = 1
    base_workload: WorkloadSpec | None = None

    def __post_init__(self) -> None:
        """Validate TCP port and positive integer pipeline stage count."""
        if type(self.port) is not int or self.port < 0 or self.port > MAX_TCP_PORT:
            msg = f"--port must be in [0, {MAX_TCP_PORT}], got {self.port!r}"
            raise errors.MegakernelConfigError(msg)
        if type(self.pp) is not int or self.pp < 1:
            msg = f"pp must be >= 1, got {self.pp!r}"
            raise errors.MegakernelConfigError(msg)


def validate_loopback_host(host: str) -> str:
    """Validate that `host` is a strict loopback address."""
    cleaned = host.strip()
    if cleaned not in LOOPBACK_HOSTS:
        msg = f"--host must be loopback ({sorted(LOOPBACK_HOSTS)}), got {host!r}"
        raise errors.MegakernelConfigError(msg)
    return cleaned


def _validate_upload_filename(raw_name: object) -> str:
    """Validate uploaded trace filename against path traversal and suffixes."""
    if type(raw_name) is not str or not raw_name.strip():
        msg = "Upload requires a non-empty filename"
        raise errors.MegakernelConfigError(msg)
    cleaned = raw_name.strip()
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
    ):
        msg = f"Invalid upload filename: {raw_name!r}"
        raise errors.MegakernelConfigError(msg)
    if not cleaned.lower().endswith(ALLOWED_UPLOAD_SUFFIXES):
        msg = (
            f"Unsupported upload extension {cleaned!r}; "
            f"expected {ALLOWED_UPLOAD_SUFFIXES}"
        )
        raise errors.MegakernelConfigError(msg)
    return cleaned


def _has_empirical_measurements(measurements: MeasurementsData) -> bool:
    """Return True when `measurements` contains empirical non-prior metrics."""
    if measurements.source_kind == "architectural_prior":
        return False
    return any(
        (
            measurements.launch_gap_p50_us is not None,
            bool(measurements.collective_calls),
            measurements.step_coverage is not None,
            measurements.step_time_us is not None,
            measurements.per_op_step_us is not None,
            measurements.host_head_p50_us is not None,
            measurements.dcn_bw_gbps is not None,
            measurements.ring_plan is not None,
        )
    )


def _sanitize_upload_error(
    exc: Exception, tmp_dir: str, upload_path: Path, filename: str
) -> str:
    """Strip ephemeral upload directory paths from user-facing HTTP errors."""
    text = str(exc).replace(str(upload_path), filename)
    if upload_path.name != filename:
        text = text.replace(upload_path.name, filename)
    return text.replace(tmp_dir, "<upload>")


class _WorkbenchServerState:
    """Mutable session state held by the loopback workbench HTTP server."""

    def __init__(
        self,
        profile: ModelProfile,
        chip_spec: ChipSpec,
        *,
        measurements: MeasurementsData | None = None,
        pp: int = 1,
        base_workload: WorkloadSpec | None = None,
    ) -> None:
        """Initialize server state with model, chip, and optional calibration."""
        self.profile = profile
        self.chip_spec = chip_spec
        self.pp = pp
        self.base_workload = base_workload
        self._lock = threading.Lock()
        self._calibration_lock = threading.Lock()
        self.measurements = measurements
        self.sweep = advise_regimes(
            profile,
            chip_spec,
            options=RegimeSweepOptions(
                base_workload=base_workload, measurements=measurements
            ),
        )

    def snapshot(self) -> tuple[MeasurementsData | None, AdvisorSweepReport]:
        """Return a thread-safe `(measurements, sweep)` snapshot pair."""
        with self._lock:
            return self.measurements, self.sweep

    def _commit_calibration_locked(
        self,
        measurements: MeasurementsData | None,
        calibrated_payload: Mapping[str, object],
    ) -> dict[str, object]:
        """Validate, serialize, and commit state under `_calibration_lock`."""
        updated_sweep = advise_regimes(
            self.profile,
            self.chip_spec,
            options=RegimeSweepOptions(
                base_workload=self.base_workload, measurements=measurements
            ),
        )
        un_dec, un_pre = (
            resolve_unoverridden_phase_layout(
                updated_sweep,
                phase,
                profile=self.profile,
                base_workload=self.base_workload,
            )
            for phase in (DEFAULT_PHASE, "prefill")
        )
        response_dict: dict[str, object] = {
            "measurements": dict(calibrated_payload),
            "active": measurements is not None,
            "measurements_source": calibrated_source_label(measurements),
            "regimes": serialize_workbench_regimes(
                self.profile, updated_sweep, un_dec, un_pre
            ),
            "regime_evals": build_regime_evals(
                self.profile,
                self.chip_spec,
                updated_sweep,
                measurements,
            ),
            "audit_inner_html": extract_advisor_body_html(updated_sweep),
        }
        json.dumps(response_dict, sort_keys=True, allow_nan=False)
        with self._lock:
            self.measurements = measurements
            self.sweep = updated_sweep
        return response_dict

    def commit_calibration(
        self,
        measurements: MeasurementsData | None,
        calibrated_payload: Mapping[str, object],
    ) -> dict[str, object]:
        """Validate, serialize, and atomically commit calibrated server state."""
        return self.calibrate_and_commit(
            lambda: (measurements, dict(calibrated_payload))
        )

    def calibrate_and_commit(
        self,
        calibrate_fn: Callable[[], tuple[MeasurementsData | None, dict[str, object]]],
    ) -> dict[str, object]:
        """Run `calibrate_fn` and atomically commit under `_calibration_lock`."""
        with self._calibration_lock:
            measurements, calibrated_payload = calibrate_fn()
            return self._commit_calibration_locked(measurements, calibrated_payload)


def _upload_disk_name(filename: str) -> str:
    """Normalize only the validated upload extension to lowercase for disk dispatch."""
    lowered = filename.lower()
    for suffix in ALLOWED_UPLOAD_SUFFIXES:
        if lowered.endswith(suffix):
            return f"{filename[: -len(suffix)]}{suffix}"
    msg = f"Unsupported upload extension: {filename!r}"
    raise errors.MegakernelConfigError(msg)


def _opt_pos_int(body: Mapping[str, object], key: str) -> int | None:
    """Parse an optional positive integer field from a JSON payload."""
    raw = body.get(key)
    if raw is None:
        return None
    if type(raw) is not int or raw < 1:
        msg = f"{key} must be >= 1, got {raw!r}"
        raise errors.MegakernelConfigError(msg)
    return raw


def _opt_pow2_int(body: Mapping[str, object], key: str) -> int | None:
    """Parse an optional power-of-2 integer `>= 1` field from a JSON payload."""
    val = _opt_pos_int(body, key)
    if val is not None and (val & (val - 1)) != 0:
        msg = f"{key} must be a power of 2 >= 1, got {val!r}"
        raise errors.MegakernelConfigError(msg)
    return val


def _opt_source_scope(body: Mapping[str, object]) -> str | None:
    """Parse an optional calibration source scope from a JSON payload."""
    raw = body.get("scope")
    if raw is None:
        return None
    valid_scopes = sorted(VALID_SOURCE_SCOPES - {""})
    if type(raw) is not str or raw not in valid_scopes:
        msg = f"scope must be one of {valid_scopes}, got {raw!r}"
        raise errors.MegakernelConfigError(msg)
    return raw


def _parse_calibrate_source_overrides(
    body: Mapping[str, object],
) -> _CalibrateSourceOverrides:
    """Validate optional trace-source workload metadata in `/api/calibrate`."""
    raw_phase = body.get("phase")
    explicit_phase: Phase | None = (
        cast("Phase", opt_enum_field(body, "phase", DEFAULT_PHASE, get_args(Phase)))
        if raw_phase is not None
        else None
    )
    return _CalibrateSourceOverrides(
        pp=_opt_pos_int(body, "pp"),
        phase=explicit_phase,
        batch=_opt_pos_int(body, "batch"),
        tp=_opt_pow2_int(body, "tp"),
        ep=_opt_pos_int(body, "ep"),
        dp=_opt_pos_int(body, "dp"),
        dcp=_opt_pow2_int(body, "dcp"),
        pcp=_opt_pow2_int(body, "pcp"),
        scope=_opt_source_scope(body),
    )


def _resolve_effective_trace_axes(
    overrides: _CalibrateSourceOverrides,
    trace_phase: Phase,
) -> tuple[int | None, int | None, int | None]:
    """Normalize raw trace `(tp, dcp, pcp)` to effective workload-scoping axes."""
    if overrides.tp is None and overrides.dcp is None and overrides.pcp is None:
        return None, None, None
    probe = WorkloadSpec(
        phase=trace_phase,
        tp=overrides.tp or 1,
        dcp=overrides.dcp or 1,
        pcp=overrides.pcp or 1,
    )
    eff_tp = effective_tp(probe) if overrides.tp is not None else None
    eff_dcp = effective_dcp(probe) if overrides.dcp is not None else None
    eff_pcp = effective_pcp(probe) if overrides.pcp is not None else None
    return eff_tp, eff_dcp, eff_pcp


def _validate_precalibrated_overrides(
    filename: str,
    loaded: MeasurementsData,
    overrides: _CalibrateSourceOverrides,
    *,
    num_layers: int | None = None,
) -> None:
    """Reject `/api/calibrate` overrides conflicting with recorded metadata."""
    if (
        num_layers is not None
        and loaded.source_pp is not None
        and loaded.source_pp > num_layers
    ):
        msg = (
            f"Pre-calibrated measurements upload {filename!r} records "
            f"source.pp={loaded.source_pp}, exceeding model num_layers ({num_layers})"
        )
        raise errors.MegakernelConfigError(msg)
    is_prior = loaded.source_kind == "architectural_prior"
    if is_prior and overrides.phase is not None:
        msg = (
            f"Pre-calibrated measurements upload {filename!r} is an "
            f"architectural prior, incompatible with requested "
            f"phase={overrides.phase!r}"
        )
        raise errors.MegakernelConfigError(msg)
    valid_phases = get_args(Phase)
    source_phase = loaded.source_phase.strip().lower()
    resolved_phase: Phase = (
        overrides.phase
        if overrides.phase is not None
        else (
            cast("Phase", source_phase)
            if source_phase in valid_phases
            else DEFAULT_PHASE
        )
    )
    eff_tp, eff_dcp, eff_pcp = _resolve_effective_trace_axes(overrides, resolved_phase)
    checks: tuple[tuple[str, object, object], ...] = (
        ("pp", overrides.pp, loaded.source_pp),
        ("batch", overrides.batch, loaded.source_batch),
        ("tp", eff_tp, loaded.source_tp),
        ("ep", overrides.ep, loaded.source_ep),
        ("dp", overrides.dp, loaded.source_dp),
        ("dcp", eff_dcp, loaded.source_dcp),
        ("pcp", eff_pcp, loaded.source_pcp),
        ("scope", overrides.scope, loaded.source_scope or None),
    )
    for field_name, requested, recorded in checks:
        if requested is not None and (is_prior or recorded != requested):
            msg = (
                f"Pre-calibrated measurements upload {filename!r} records "
                f"source_{field_name}={recorded!r}, incompatible with requested "
                f"{field_name}={requested!r}"
            )
            raise errors.MegakernelConfigError(msg)


def _load_precalibrated_json_upload(
    state: _WorkbenchServerState,
    upload_path: Path,
    parsed_doc: dict[object, object],
    *,
    overrides: _CalibrateSourceOverrides,
) -> tuple[MeasurementsData | None, dict[str, object]]:
    """Validate and load an uploaded `advisor.measurements.v1` JSON document."""
    filename = upload_path.name
    loaded = load_measurements(
        upload_path,
        chip_name=state.chip_spec.name,
        model_name=state.profile.name,
        phase_name=overrides.phase,
        model_canonicalizer=canonicalize_model_name,
    )
    _validate_precalibrated_overrides(
        filename, loaded, overrides, num_layers=state.profile.num_layers
    )
    typed_doc: dict[str, object] = {str(key): val for key, val in parsed_doc.items()}
    if loaded.source_kind == "architectural_prior" and not _has_empirical_measurements(
        loaded
    ):
        return None, typed_doc
    if not _has_empirical_measurements(loaded):
        msg = f"Calibration upload {filename!r} contains zero empirical metrics"
        raise errors.MegakernelConfigError(msg)
    return loaded, typed_doc


def _calibrate_in_tempdir(
    state: _WorkbenchServerState,
    upload_path: Path,
    raw_bytes: bytes,
    *,
    overrides: _CalibrateSourceOverrides,
) -> tuple[MeasurementsData | None, dict[str, object]]:
    """Validate and calibrate an uploaded file inside `upload_path.parent`."""
    filename = upload_path.name
    cal_pp = state.pp if overrides.pp is None else overrides.pp
    upload_path.write_bytes(raw_bytes)
    if filename.lower().endswith(".json"):
        try:
            parsed_doc = load_strict_json(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            msg = f"Invalid JSON upload {filename}: {exc}"
            raise errors.MegakernelConfigError(msg) from exc
        if type(parsed_doc) is dict and parsed_doc.get("schema") == MEASUREMENTS_SCHEMA:
            return _load_precalibrated_json_upload(
                state,
                upload_path,
                parsed_doc,
                overrides=overrides,
            )
    out_json = upload_path.parent / "calibrated.json"
    is_preset = state.profile.name in models.MODEL_PRESETS
    if not is_preset and cal_pp > state.profile.num_layers:
        msg = f"pp ({cal_pp}) exceeds model num_layers ({state.profile.num_layers})"
        raise errors.MegakernelConfigError(msg)
    trace_phase = DEFAULT_PHASE if overrides.phase is None else overrides.phase
    eff_tp, eff_dcp, eff_pcp = _resolve_effective_trace_axes(overrides, trace_phase)
    payload = calibrate_trace(
        upload_path,
        out_json,
        options=CalibrateOptions(
            chip=state.chip_spec.name,
            model=state.profile.name if is_preset else None,
            phase=trace_phase,
            batch=overrides.batch,
            tp=eff_tp,
            ep=overrides.ep,
            dp=overrides.dp,
            num_layers=(None if is_preset else ceil(state.profile.num_layers / cal_pp)),
            pp=cal_pp,
            dcp=eff_dcp,
            pcp=eff_pcp,
            scope=overrides.scope,
        ),
    )
    loaded = load_measurements(
        out_json,
        chip_name=state.chip_spec.name,
        model_name=state.profile.name,
        phase_name=overrides.phase,
        model_canonicalizer=canonicalize_model_name,
    )
    if not _has_empirical_measurements(loaded):
        msg = f"Calibration trace {filename!r} yielded zero empirical metrics"
        raise errors.MegakernelConfigError(msg)
    return loaded, dict(payload)


def _calibrate_uploaded_bytes(
    state: _WorkbenchServerState,
    filename: str,
    raw_bytes: bytes,
    *,
    overrides: _CalibrateSourceOverrides | None = None,
) -> tuple[MeasurementsData | None, dict[str, object]]:
    """Validate and calibrate uploaded bytes without mutating live state."""
    effective_overrides = overrides or _CalibrateSourceOverrides()
    with tempfile.TemporaryDirectory(prefix="mka_wb_upload_") as tmp_dir:
        upload_path = Path(tmp_dir) / _upload_disk_name(filename)
        try:
            return _calibrate_in_tempdir(
                state,
                upload_path,
                raw_bytes,
                overrides=effective_overrides,
            )
        except (errors.MegakernelConfigError, ValueError, OSError) as exc:
            raise errors.MegakernelConfigError(
                _sanitize_upload_error(exc, tmp_dir, upload_path, filename)
            ) from exc


def _default_layout_for_phase(
    active_sweep: AdvisorSweepReport,
    body: Mapping[str, object],
    *,
    profile: ModelProfile | None = None,
    base_workload: WorkloadSpec | None = None,
) -> ParallelismRecommendation:
    """Return the un-overridden sweep layout matching requested phase and mesh."""
    raw_phase = body.get("phase")
    phase = raw_phase if type(raw_phase) is str else None
    layout = resolve_unoverridden_phase_layout(
        active_sweep,
        phase,
        profile=profile,
        base_workload=base_workload,
    )
    if type(phase) is str and phase.strip().lower() == "prefill":
        return layout
    sat = (
        dict(active_sweep.unoverridden_phase_layouts).get("saturation")
        or active_sweep.saturation_parallelism
    )
    if sat is None:
        return layout
    axes = WORKLOAD_MESH_AXES
    req_vals = [
        getattr(layout, ax) if body.get(ax) is None else body.get(ax) for ax in axes
    ]
    sat_axes = tuple(getattr(sat, ax) for ax in axes)
    if (
        all(type(v) is int for v in req_vals)
        and tuple(req_vals) == sat_axes
        and tuple(req_vals) != tuple(getattr(layout, ax) for ax in axes)
    ):
        return resolve_unoverridden_phase_layout(
            replace(active_sweep, parallelism=sat, prefill_parallelism=None),
            phase,
            profile=profile,
            base_workload=base_workload,
        )
    return layout


def _extract_server_table_tombstones(
    body: Mapping[str, object], *, known_tables: frozenset[str] | None = None
) -> tuple[dict[str, object], frozenset[str]]:
    """Strip `None` table tombstones from `body` before strict boolean validation."""
    raw = body.get("host_table_hbm_overrides")
    if not isinstance(raw, Mapping):
        return dict(body), frozenset()
    tombstones = {
        k.strip()
        for k, v in raw.items()
        if v is None and isinstance(k, str) and k.strip()
    }
    if known_tables is not None and (unknown := tombstones - known_tables):
        names = ", ".join(sorted(unknown))
        msg = f"Unknown host table(s) in host_table_hbm_overrides: {names}"
        raise errors.MegakernelConfigError(msg)
    if not tombstones:
        return dict(body), frozenset()
    cleaned = {
        k: v
        for k, v in raw.items()
        if not (v is None and isinstance(k, str) and k.strip())
    }
    sanitized = (
        {**body, "host_table_hbm_overrides": cleaned}
        if cleaned
        else {k: v for k, v in body.items() if k != "host_table_hbm_overrides"}
    )
    return sanitized, frozenset(tombstones)


def _merge_server_table_overrides(
    base_workload: WorkloadSpec | None,
    request_overrides: tuple[tuple[str, bool], ...] | None,
    tombstones: frozenset[str] = frozenset(),
) -> tuple[tuple[str, bool], ...] | None:
    """Layer CLI host-table overrides beneath explicit JSON overrides."""
    base_ovr = None if base_workload is None else base_workload.host_table_hbm_overrides
    if not tombstones:
        if request_overrides is None:
            return base_ovr
        if request_overrides == ():
            return ()
    merged: dict[str, bool] = dict(base_ovr) if base_ovr else {}
    for name in tombstones:
        merged.pop(name, None)
    if request_overrides:
        merged.update(request_overrides)
    return tuple(sorted(merged.items())) if merged else None


def _apply_base_tuning_defaults(
    workload: WorkloadSpec,
    body: Mapping[str, object],
    base_workload: WorkloadSpec,
    tombstones: frozenset[str] = frozenset(),
) -> WorkloadSpec:
    """Apply `base_workload` tuning and efficiency defaults for omitted keys."""
    eff_copy_fields = (
        "eta_hbm",
        "eta_dense",
        "eta_moe_grouped",
        "eta_ici",
    )
    nullable_reset_fields, non_nullable_tuning_fields = workload_server_field_groups()
    raw_efficiency = body.get("efficiency")
    # Direct Python callers pass unvalidated mappings to _apply_base_tuning_defaults.
    if raw_efficiency is not None and not isinstance(raw_efficiency, Mapping):
        msg = "efficiency must be a JSON object mapping eta keys to values"
        raise errors.MegakernelConfigError(msg)
    eff_source: Mapping[str, object] = (
        raw_efficiency if raw_efficiency is not None else body
    )
    parsed_eff_vars = vars(workload.efficiency)
    eff_updates: dict[str, Any] = {
        field_name: parsed_eff_vars[field_name]
        for field_name in eff_copy_fields
        if eff_source.get(field_name) is not None
    }
    efficiency = replace(base_workload.efficiency, **eff_updates)
    base_vars = vars(base_workload)
    workload_updates: dict[str, Any] = {
        field_name: base_vars[field_name]
        for field_name in nullable_reset_fields
        if field_name not in body
    }
    for field_name in non_nullable_tuning_fields:
        if body.get(field_name) is None:
            workload_updates[field_name] = base_vars[field_name]
    return replace(
        workload,
        **workload_updates,
        host_table_hbm_overrides=_merge_server_table_overrides(
            base_workload, workload.host_table_hbm_overrides, tombstones
        ),
        efficiency=efficiency,
    )


def _workload_with_server_defaults(
    body: Mapping[str, object],
    base_workload: WorkloadSpec | None,
    layout: ParallelismRecommendation,
    *,
    known_tables: frozenset[str] | None = None,
) -> WorkloadSpec:
    """Inherit omitted sweep mesh axes and base tuning before JSON overrides."""
    sanitized_body, tombstones = _extract_server_table_tombstones(
        body, known_tables=known_tables
    )
    parsed = workload_spec_from_mapping(sanitized_body)
    target_layout = ParallelLayout(
        tp=layout.tp if body.get("tp") is None else parsed.tp,
        ep=layout.ep if body.get("ep") is None else parsed.ep,
        dp=layout.dp if body.get("dp") is None else parsed.dp,
        pp=layout.pp if body.get("pp") is None else parsed.pp,
        dcp=layout.dcp if body.get("dcp") is None else parsed.dcp,
        pcp=layout.pcp if body.get("pcp") is None else parsed.pcp,
        layer_groups=(
            layout.layer_groups
            if body.get("layer_groups") is None
            else parsed.layer_groups
        ),
        execution=layout.execution,
        host_table_hbm_overrides=layout.host_table_hbm_overrides,
    )
    resolved = (
        parsed
        if base_workload is None
        else _apply_base_tuning_defaults(
            parsed, sanitized_body, base_workload, tombstones
        )
    )
    with_axes = resolved.with_layout(target_layout, override_layer_groups=True)
    if body.get("kv_split") is not None:
        return replace(with_axes, kv_split=parsed.kv_split)
    return with_axes


STARTUP_SWEPT_FIELDS: tuple[str, ...] = (
    "batch",
    "isl",
    "osl",
    "context",
    "prefix_hit_rate",
    "spec_tokens",
    "chunk_size",
    "microbatches",
    "batch_explicit",
    "tp",
    "ep",
    "dp",
    "pp",
    "dcp",
    "pcp",
    "layer_groups",
    "moe_mode",
    "moe_mode_explicit",
    "execution",
    "layout_execution",
    "host_table_hbm_overrides",
    "layout_host_table_hbm_overrides",
)


def _matches_startup_bucket_schedule(
    workload: WorkloadSpec, sweep: AdvisorSweepReport
) -> bool:
    """Return True when `workload` matches the startup sweep mesh and tuning."""
    ref = sweep_reference_workload(sweep, phase=workload.phase)
    req_mesh, sat = mesh_tuple(workload), sweep.saturation_parallelism
    is_sat_match = (
        workload.phase in ("decode", "verify")
        and sat is not None
        and req_mesh == mesh_tuple(sat)
        and req_mesh != mesh_tuple(ref)
    )
    mesh_ok = req_mesh == mesh_tuple(ref) or is_sat_match
    expected_wl = ref
    if is_sat_match and sat is not None:
        sat_exec = (
            sweep.base_execution if sweep.base_execution is not None else sat.execution
        )
        sat_tbls = (
            sweep.base_host_table_hbm_overrides
            if sweep.base_host_table_hbm_overrides is not None
            else sat.host_table_hbm_overrides
        )
        expected_wl = replace(
            ref,
            execution=sat_exec,
            host_table_hbm_overrides=sat_tbls,
            layout_execution=sat.execution,
            layout_host_table_hbm_overrides=sat.host_table_hbm_overrides,
        )
    moe_ok = (workload.moe_mode, workload.moe_mode_explicit) == (
        ref.moe_mode,
        ref.moe_mode_explicit,
    ) or any(
        entry.phase == workload.phase
        and entry.workload.get("moe_mode") == workload.moe_mode
        and bool(entry.workload.get("moe_mode_explicit")) == workload.moe_mode_explicit
        for entry in sweep.regimes
    )
    if (
        not mesh_ok
        or not moe_ok
        or workload.effective_execution != expected_wl.effective_execution
        or workload.effective_host_table_hbm_overrides
        != expected_wl.effective_host_table_hbm_overrides
    ):
        return False
    vmem = (
        workload.vmem_budget_mib
        if workload.vmem_budget_mib is not None
        else sweep.vmem_budget_mib
    )
    ref_vmem = (
        ref.vmem_budget_mib
        if ref.vmem_budget_mib is not None
        else sweep.vmem_budget_mib
    )
    normalized = replace(
        workload,
        **{field_name: getattr(ref, field_name) for field_name in STARTUP_SWEPT_FIELDS},
        vmem_budget_mib=ref.vmem_budget_mib
        if math.isclose(vmem, ref_vmem, rel_tol=0.0, abs_tol=1e-6)
        else workload.vmem_budget_mib,
    )
    return normalized == ref


def _handle_calibrate_route(
    state: _WorkbenchServerState, body: Mapping[str, object]
) -> tuple[HTTPStatus, dict[str, object]]:
    """Validate and apply a `/api/calibrate` trace or measurements upload."""
    reject_unknown_keys(body, ALLOWED_CALIBRATE_KEYS, "calibrate")
    filename = _validate_upload_filename(body.get("filename"))
    encoded = body.get("content_base64")
    if type(encoded) is not str:
        msg = "Upload requires string content_base64"
        raise errors.MegakernelConfigError(msg)
    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        msg = f"Invalid base64 payload: {exc}"
        raise errors.MegakernelConfigError(msg) from exc
    if len(raw_bytes) > MAX_TRACE_UPLOAD_BYTES:
        return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
            "error": f"Decoded trace exceeds {MAX_TRACE_UPLOAD_BYTES} byte limit"
        }
    overrides = _parse_calibrate_source_overrides(body)
    return HTTPStatus.OK, state.calibrate_and_commit(
        lambda: _calibrate_uploaded_bytes(
            state,
            filename,
            raw_bytes,
            overrides=overrides,
        )
    )


def _resolve_route_workload(
    state: _WorkbenchServerState,
    body: Mapping[str, object],
    known_tables: frozenset[str],
) -> tuple[MeasurementsData | None, AdvisorSweepReport, WorkloadSpec]:
    """Snapshot server state and build workload with phase/layout/table defaults."""
    active_measurements, active_sweep = state.snapshot()
    default_layout = _default_layout_for_phase(
        active_sweep, body, profile=state.profile, base_workload=state.base_workload
    )
    workload = _workload_with_server_defaults(
        body, state.base_workload, default_layout, known_tables=known_tables
    )
    return active_measurements, active_sweep, workload


def _dispatch_post_route(
    state: _WorkbenchServerState, route: str, body: Mapping[str, object]
) -> tuple[HTTPStatus, dict[str, object]]:
    """Route a decoded JSON POST payload to the matching Python advisor API."""
    known_tables = frozenset(table.name for table in state.profile.host_tables)
    if route == "/api/calibrate":
        return _handle_calibrate_route(state, body)
    if route == "/api/advise":
        active_measurements, _, workload = _resolve_route_workload(
            state, body, known_tables
        )
        return HTTPStatus.OK, evaluate_workbench_payload(
            state.profile,
            workload,
            state.chip_spec,
            measurements=active_measurements,
        )
    if route == "/api/phase_map":
        active_measurements, active_sweep, workload = _resolve_route_workload(
            state, body, known_tables
        )
        matches_startup = _matches_startup_bucket_schedule(workload, active_sweep)
        payload = build_phase_map_payload(
            state.profile,
            state.chip_spec,
            active_sweep,
            options=PhaseMapOptions(
                phase=workload.phase,
                base_workload=workload,
                measurements=active_measurements,
                include_bucket_schedule=matches_startup,
            ),
        )
        if not matches_startup:
            payload["bucket_schedule_note"] = (
                "Bucket schedule reflects startup layout/scratchpad and is omitted "
                "for custom mesh or scratchpad overrides."
            )
        return HTTPStatus.OK, payload
    return HTTPStatus.NOT_FOUND, {"error": "Unknown route"}


class _WorkbenchHTTPServer(ThreadingHTTPServer):
    """Loopback `ThreadingHTTPServer` holding typed workbench session state."""

    def __init__(
        self,
        server_address: tuple[str, int],
        state: _WorkbenchServerState,
    ) -> None:
        """Bind server socket and attach `state`."""
        self.workbench_state = state
        super().__init__(server_address, _WorkbenchHandler)
        requested_host = str(server_address[0])
        bound_host = str(self.server_address[0])
        bound_port = int(self.server_address[1])
        host_names = {requested_host, bound_host}
        self.allowed_authorities: frozenset[str] = frozenset(
            f"[{name}]:{bound_port}" if ":" in name else f"{name}:{bound_port}"
            for name in host_names
        )
        self.allowed_origins: frozenset[str] = frozenset(
            f"http://{authority}" for authority in self.allowed_authorities
        )
        self._on_ready_lock = threading.Lock()
        self._on_ready: Callable[[], object] | None = None

    def set_on_ready(self, callback: Callable[[], object] | None) -> None:
        """Register a one-shot callback run after `serve_forever` starts polling."""
        with self._on_ready_lock:
            self._on_ready = callback

    def service_actions(self) -> None:
        """Invoke base server actions and launch any registered ready callback once."""
        super().service_actions()
        with self._on_ready_lock:
            callback = self._on_ready
            self._on_ready = None
        if callback is not None:
            threading.Thread(
                target=callback,
                name="workbench-browser-open",
                daemon=True,
            ).start()


class _WorkbenchHTTPServerV6(_WorkbenchHTTPServer):
    """IPv6 loopback `ThreadingHTTPServer` bound to `::1`."""

    address_family = socket.AF_INET6


def _select_server_class(host: str) -> type[_WorkbenchHTTPServer]:
    """Select IPv6 or IPv4 loopback HTTP server class matching `host`."""
    return _WorkbenchHTTPServerV6 if host == "::1" else _WorkbenchHTTPServer


def _format_server_url(host: str, port: int) -> str:
    """Format an HTTP URL bracketing literal IPv6 host addresses."""
    formatted_host = f"[{host}]" if ":" in host else host
    return f"http://{formatted_host}:{port}/"


class _WorkbenchHandler(BaseHTTPRequestHandler):
    """HTTP handler serving `/` and `/api/{advise,phase_map,calibrate}`."""

    def log_message(self, *unused_args: object, **unused_kwargs: object) -> None:
        """Silence default stderr request logging during CLI/test runs."""

    def _state(self) -> _WorkbenchServerState:
        """Return typed workbench session state attached to the server."""
        return cast("_WorkbenchHTTPServer", self.server).workbench_state

    def _send_bytes(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        """Write an HTTP response with explicit status, type, and length."""
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: Mapping[str, object]) -> None:
        """Serialize `payload` as strict UTF-8 JSON and transmit."""
        self._send_bytes(
            status,
            json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _parse_content_length(self) -> tuple[int | None, str | None]:
        """Validate strict HTTP framing headers and return `(length, error)`."""
        if self.headers.get_all("Transfer-Encoding"):
            return None, "Transfer-Encoding is not supported"
        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) != 1:
            return None, "Invalid Content-Length"
        raw_cl = cl_headers[0]
        if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
            return None, "Invalid Content-Length"
        return int(raw_cl), None

    def _read_json_body(
        self, max_bytes: int
    ) -> tuple[HTTPStatus | None, dict[str, object]]:
        """Read and parse a strict size-bounded JSON POST body."""
        content_length, header_err = self._parse_content_length()
        if content_length is None:
            return HTTPStatus.BAD_REQUEST, {"error": header_err or "Invalid headers"}
        if content_length > max_bytes:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                "error": f"Payload exceeds {max_bytes} byte limit"
            }
        raw_body = self.rfile.read(content_length)
        if len(raw_body) != content_length:
            return HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"}
        try:
            decoded = load_strict_json(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"}
        mapped = as_mapping(decoded)
        if mapped is None:
            return HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object body"}
        return None, dict(mapped)

    def _reject_untrusted_request(self, *, require_json: bool = False) -> bool:
        """Refuse non-loopback Host, foreign Origin, and non-JSON POST payloads."""
        server = cast("_WorkbenchHTTPServer", self.server)
        host_headers = self.headers.get_all("Host") or []
        if (
            len(host_headers) != 1
            or host_headers[0].strip().lower() not in server.allowed_authorities
        ):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Host header"})
            self.close_connection = True
            return True
        origin_headers = self.headers.get_all("Origin") or []
        if len(origin_headers) > 1 or (
            origin_headers
            and origin_headers[0].strip().lower() not in server.allowed_origins
        ):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden Origin header"})
            self.close_connection = True
            return True
        if require_json:
            ct_headers = self.headers.get_all("Content-Type") or []
            media_type = (
                ct_headers[0].split(";", 1)[0].strip().lower()
                if len(ct_headers) == 1
                else ""
            )
            if media_type != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"error": "POST requires Content-Type: application/json"},
                )
                self.close_connection = True
                return True
        return False

    def do_GET(self) -> None:
        """Serve the pre-hydrated live Fusion Workbench HTML document."""
        if self._reject_untrusted_request():
            return
        if self.path not in ("/", "/index.html"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        state = self._state()
        active_measurements, active_sweep = state.snapshot()
        html_doc = render_workbench_html(
            state.profile,
            state.chip_spec,
            active_sweep,
            mode="live",
            measurements=active_measurements,
        )
        self._send_bytes(
            HTTPStatus.OK, html_doc.encode("utf-8"), "text/html; charset=utf-8"
        )

    def do_POST(self) -> None:
        """Dispatch JSON POST requests to live Python advisor endpoints."""
        if self._reject_untrusted_request(require_json=True):
            return
        max_bytes = (
            MAX_TRACE_UPLOAD_JSON_BODY_BYTES
            if self.path == "/api/calibrate"
            else MAX_JSON_BODY_BYTES
        )
        err_status, body = self._read_json_body(max_bytes)
        if err_status is not None:
            self._send_json(err_status, body)
            return
        try:
            status, payload = _dispatch_post_route(self._state(), self.path, body)
            self._send_json(status, payload)
        except (errors.MegakernelConfigError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_workbench_server(
    *,
    model: str | ModelProfile,
    chip: str | ChipSpec = DEFAULT_CHIP,
    host: str | None = None,
    port: int | None = None,
    options: WorkbenchServerOptions | None = None,
) -> _WorkbenchHTTPServer:
    """Create a loopback-bound workbench HTTP server."""
    server_options = options or WorkbenchServerOptions()
    bind_host = server_options.host if host is None else host
    bind_port = server_options.port if port is None else port
    safe_host = validate_loopback_host(bind_host)
    if type(bind_port) is not int or bind_port < 0 or bind_port > MAX_TCP_PORT:
        msg = f"--port must be in [0, {MAX_TCP_PORT}], got {bind_port!r}"
        raise errors.MegakernelConfigError(msg)
    profile = resolve_model_profile(model)
    chip_spec = resolve_chip_spec(chip)
    loaded_measurements = (
        load_measurements(
            server_options.measurements,
            chip_name=chip_spec.name,
            model_name=profile.name,
            model_canonicalizer=canonicalize_model_name,
        )
        if server_options.measurements is not None
        else None
    )
    server_cls = _select_server_class(safe_host)
    return server_cls(
        (safe_host, bind_port),
        _WorkbenchServerState(
            profile,
            chip_spec,
            measurements=loaded_measurements,
            pp=server_options.pp,
            base_workload=server_options.base_workload,
        ),
    )


def run_workbench_server(
    *,
    model: str | ModelProfile,
    chip: str | ChipSpec = DEFAULT_CHIP,
    options: WorkbenchServerOptions | None = None,
) -> int:
    """Start the loopback Fusion Workbench server until interrupted."""
    server_options = options or WorkbenchServerOptions()
    server = create_workbench_server(
        model=model,
        chip=chip,
        host=server_options.host,
        port=server_options.port,
        options=server_options,
    )
    bound_host, bound_port = server.server_address[:2]
    url = _format_server_url(str(bound_host), bound_port)
    sys.stderr.write(f"Megakernel advisor workbench listening at {url}\n")
    sys.stderr.flush()
    if server_options.open_browser:
        server.set_on_ready(lambda: webbrowser.open(url))
    try:
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    finally:
        server.server_close()
    return 0
