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
from contextlib import suppress
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, cast, get_args

from vllm_torchtpu.megakernel.core import errors

from .calibrate import CalibrateOptions, calibrate_trace
from .chips import ChipSpec, resolve_chip_spec
from .constants import DEFAULT_CHIP, DEFAULT_PHASE, MAX_TRACE_BYTES, MEASUREMENTS_SCHEMA
from .models import (
    MODEL_PRESETS,
    ModelProfile,
    ParallelLayout,
    resolve_model_profile,
)
from .regimes import RegimeSweepOptions, advise_regimes
from .specs import (
    MeasurementsData,
    Phase,
    WorkloadSpec,
    as_mapping,
    load_measurements,
    load_strict_json,
    opt_enum_field,
    reject_unknown_keys,
    workload_spec_from_mapping,
)
from .workbench import (
    PhaseMapOptions,
    _build_regime_evals,
    _calibrated_source_label,
    build_phase_map_payload,
    evaluate_workbench_payload,
    extract_advisor_body_html,
    render_workbench_html,
    sweep_reference_workload,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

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
    {"filename", "content_base64", "pp", "phase"}
)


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

    def commit_calibration(
        self,
        measurements: MeasurementsData | None,
        calibrated_payload: Mapping[str, object],
    ) -> dict[str, object]:
        """Validate, serialize, and atomically commit calibrated server state."""
        with self._calibration_lock:
            updated_sweep = advise_regimes(
                self.profile,
                self.chip_spec,
                options=RegimeSweepOptions(
                    base_workload=self.base_workload, measurements=measurements
                ),
            )
            response_dict: dict[str, object] = {
                "measurements": dict(calibrated_payload),
                "active": measurements is not None,
                "measurements_source": _calibrated_source_label(measurements),
                "regimes": [entry.to_dict() for entry in updated_sweep.regimes],
                "regime_evals": _build_regime_evals(
                    self.profile,
                    self.chip_spec,
                    updated_sweep,
                    measurements,
                ),
                "audit_inner_html": extract_advisor_body_html(updated_sweep),
            }
            json.dumps(response_dict, allow_nan=False)
            with self._lock:
                self.measurements = measurements
                self.sweep = updated_sweep
            return response_dict


def _upload_disk_name(filename: str) -> str:
    """Normalize only the validated upload extension to lowercase for disk dispatch."""
    lowered = filename.lower()
    for suffix in ALLOWED_UPLOAD_SUFFIXES:
        if lowered.endswith(suffix):
            return f"{filename[: -len(suffix)]}{suffix}"
    return filename


def _calibrate_in_tempdir(
    state: _WorkbenchServerState,
    upload_path: Path,
    raw_bytes: bytes,
    *,
    cal_pp: int,
    explicit_phase: Phase | None,
) -> tuple[MeasurementsData | None, dict[str, object]]:
    """Validate and calibrate an uploaded file inside `upload_path.parent`."""
    filename = upload_path.name
    upload_path.write_bytes(raw_bytes)
    if filename.lower().endswith(".json"):
        try:
            parsed_doc = load_strict_json(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            msg = f"Invalid JSON upload {filename}: {exc}"
            raise errors.MegakernelConfigError(msg) from exc
        if type(parsed_doc) is dict and parsed_doc.get("schema") == MEASUREMENTS_SCHEMA:
            loaded = load_measurements(
                upload_path,
                chip_name=state.chip_spec.name,
                model_name=state.profile.name,
                phase_name=explicit_phase,
            )
            if (
                loaded.source_kind == "architectural_prior"
                and not _has_empirical_measurements(loaded)
            ):
                return None, dict(parsed_doc)
            if not _has_empirical_measurements(loaded):
                msg = f"Calibration upload {filename!r} contains zero empirical metrics"
                raise errors.MegakernelConfigError(msg)
            return loaded, dict(parsed_doc)
    out_json = upload_path.parent / "calibrated.json"
    is_preset = state.profile.name in MODEL_PRESETS
    trace_phase = DEFAULT_PHASE if explicit_phase is None else explicit_phase
    payload = calibrate_trace(
        upload_path,
        out_json,
        options=CalibrateOptions(
            chip=state.chip_spec.name,
            model=state.profile.name if is_preset else None,
            phase=trace_phase,
            num_layers=(None if is_preset else ceil(state.profile.num_layers / cal_pp)),
            pp=cal_pp,
        ),
    )
    loaded = load_measurements(
        out_json,
        chip_name=state.chip_spec.name,
        model_name=state.profile.name,
        phase_name=explicit_phase,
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
    pp: int | None = None,
    explicit_phase: Phase | None = None,
) -> tuple[MeasurementsData | None, dict[str, object]]:
    """Validate and calibrate uploaded bytes without mutating live state."""
    cal_pp = state.pp if pp is None else pp
    with tempfile.TemporaryDirectory(prefix="mka_wb_upload_") as tmp_dir:
        upload_path = Path(tmp_dir) / _upload_disk_name(filename)
        try:
            return _calibrate_in_tempdir(
                state,
                upload_path,
                raw_bytes,
                cal_pp=cal_pp,
                explicit_phase=explicit_phase,
            )
        except (errors.MegakernelConfigError, ValueError, OSError) as exc:
            raise errors.MegakernelConfigError(
                _sanitize_upload_error(exc, tmp_dir, upload_path, filename)
            ) from exc


def _default_layout_for_phase(
    active_sweep: AdvisorSweepReport, body: Mapping[str, object]
) -> ParallelismRecommendation:
    """Return the sweep default layout matching the requested serving phase."""
    raw_phase = body.get("phase")
    normalized_phase = raw_phase.strip().lower() if type(raw_phase) is str else None
    if normalized_phase == "prefill" and active_sweep.prefill_parallelism is not None:
        return active_sweep.prefill_parallelism
    return active_sweep.parallelism


def _apply_base_tuning_defaults(
    workload: WorkloadSpec,
    body: Mapping[str, object],
    base_workload: WorkloadSpec,
) -> WorkloadSpec:
    """Apply `base_workload` tuning and efficiency defaults for omitted keys."""
    if "efficiency" in body:
        efficiency = workload.efficiency
    else:
        base_eff = base_workload.efficiency
        parsed_eff = workload.efficiency
        efficiency = replace(
            base_eff,
            eta_hbm=(
                parsed_eff.eta_hbm
                if body.get("eta_hbm") is not None
                else base_eff.eta_hbm
            ),
            eta_dense=(
                parsed_eff.eta_dense
                if body.get("eta_dense") is not None
                else base_eff.eta_dense
            ),
            eta_moe_grouped=(
                parsed_eff.eta_moe_grouped
                if body.get("eta_moe_grouped") is not None
                else base_eff.eta_moe_grouped
            ),
            eta_ici=(
                parsed_eff.eta_ici
                if body.get("eta_ici") is not None
                else base_eff.eta_ici
            ),
        )
    return replace(
        workload,
        kv_split=workload.kv_split if "kv_split" in body else base_workload.kv_split,
        segment_layers=(
            workload.segment_layers
            if "segment_layers" in body
            else base_workload.segment_layers
        ),
        moe_mode=workload.moe_mode if "moe_mode" in body else base_workload.moe_mode,
        moe_mode_explicit=(
            workload.moe_mode_explicit
            if "moe_mode_explicit" in body
            else base_workload.moe_mode_explicit
        ),
        vmem_alias=(
            workload.vmem_alias if "vmem_alias" in body else base_workload.vmem_alias
        ),
        vmem_fit_headroom=(
            workload.vmem_fit_headroom
            if "vmem_fit_headroom" in body
            else base_workload.vmem_fit_headroom
        ),
        tiles=workload.tiles if "tiles" in body else base_workload.tiles,
        op_overhead_us=(
            workload.op_overhead_us
            if "op_overhead_us" in body
            else base_workload.op_overhead_us
        ),
        vmem_budget_mib=(
            workload.vmem_budget_mib
            if "vmem_budget_mib" in body
            else base_workload.vmem_budget_mib
        ),
        dma_buffers=(
            workload.dma_buffers if "dma_buffers" in body else base_workload.dma_buffers
        ),
        ring_plan=(
            workload.ring_plan if "ring_plan" in body else base_workload.ring_plan
        ),
        objective=(
            workload.objective if "objective" in body else base_workload.objective
        ),
        hbm_utilization_cap=(
            workload.hbm_utilization_cap
            if "hbm_utilization_cap" in body
            else base_workload.hbm_utilization_cap
        ),
        dispatch_regime=(
            workload.dispatch_regime
            if "dispatch_regime" in body
            else base_workload.dispatch_regime
        ),
        max_rows_per_call=(
            workload.max_rows_per_call
            if "max_rows_per_call" in body
            else base_workload.max_rows_per_call
        ),
        host_head_per_op_us=(
            workload.host_head_per_op_us
            if "host_head_per_op_us" in body
            else base_workload.host_head_per_op_us
        ),
        host_head_fused_us=(
            workload.host_head_fused_us
            if "host_head_fused_us" in body
            else base_workload.host_head_fused_us
        ),
        host_head_explicit=(
            workload.host_head_explicit
            if "host_head_explicit" in body
            else base_workload.host_head_explicit
        ),
        per_op_step_us=(
            workload.per_op_step_us
            if "per_op_step_us" in body
            else base_workload.per_op_step_us
        ),
        step_coverage=(
            workload.step_coverage
            if "step_coverage" in body
            else base_workload.step_coverage
        ),
        latent_proj_tp=(
            workload.latent_proj_tp
            if "latent_proj_tp" in body
            else base_workload.latent_proj_tp
        ),
        execution=(
            workload.execution
            if workload.execution is not None
            else base_workload.execution
        ),
        host_table_hbm_overrides=_merge_server_table_overrides(
            base_workload, workload.host_table_hbm_overrides
        ),
        kv_page_size=(
            workload.kv_page_size
            if body.get("kv_page_size") is not None
            else base_workload.kv_page_size
        ),
        efficiency=efficiency,
    )


def _merge_server_table_overrides(
    base_workload: WorkloadSpec | None,
    request_overrides: tuple[tuple[str, bool], ...] | None,
) -> tuple[tuple[str, bool], ...] | None:
    """Layer CLI host-table overrides beneath explicit JSON overrides."""
    base_overrides = (
        None if base_workload is None else base_workload.host_table_hbm_overrides
    )
    if request_overrides is None:
        return base_overrides
    if not request_overrides or not base_overrides:
        return request_overrides
    merged = dict(base_overrides)
    merged.update(request_overrides)
    return tuple(sorted(merged.items()))


def _workload_with_server_defaults(
    body: Mapping[str, object],
    base_workload: WorkloadSpec | None,
    layout: ParallelismRecommendation,
) -> WorkloadSpec:
    """Inherit omitted sweep mesh axes and base tuning before JSON overrides."""
    parsed = workload_spec_from_mapping(body)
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
        else _apply_base_tuning_defaults(parsed, body, base_workload)
    )
    with_axes = resolved.with_layout(target_layout, override_layer_groups=True)
    if body.get("kv_split") is not None:
        return replace(with_axes, kv_split=parsed.kv_split)
    return with_axes


def _mesh_key(
    layout: WorkloadSpec | ParallelismRecommendation,
) -> tuple[int, int, int, int, int, int, tuple[int, ...]]:
    """Return the 6-axis parallelism and layer-group tuple for equality checks."""
    return (
        layout.tp,
        layout.ep,
        layout.dp,
        layout.pp,
        layout.dcp,
        layout.pcp,
        layout.layer_groups,
    )


def _matches_startup_layout(
    workload: WorkloadSpec,
    ref: WorkloadSpec,
    sweep: AdvisorSweepReport,
) -> bool:
    """Return True when `workload`'s 6-axis mesh matches a startup sweep layout."""
    req_mesh = _mesh_key(workload)
    if req_mesh == _mesh_key(ref):
        return True
    sat = sweep.saturation_parallelism
    return (
        workload.phase in ("decode", "verify")
        and sat is not None
        and req_mesh == _mesh_key(sat)
    )


def _matches_startup_moe_mode(
    workload: WorkloadSpec,
    ref: WorkloadSpec,
    sweep: AdvisorSweepReport,
) -> bool:
    """Return True when `moe_mode` matches `ref` or an unmodified startup regime."""
    if (workload.moe_mode, workload.moe_mode_explicit) == (
        ref.moe_mode,
        ref.moe_mode_explicit,
    ):
        return True
    return any(
        entry.phase == workload.phase
        and entry.workload.get("moe_mode") == workload.moe_mode
        and bool(entry.workload.get("moe_mode_explicit")) == workload.moe_mode_explicit
        for entry in sweep.regimes
    )


def _matches_startup_bucket_schedule(
    workload: WorkloadSpec, sweep: AdvisorSweepReport
) -> bool:
    """Return True when `workload` matches the startup sweep mesh and tuning."""
    ref = sweep_reference_workload(sweep, phase=workload.phase)
    if not _matches_startup_layout(workload, ref, sweep):
        return False
    if not _matches_startup_moe_mode(workload, ref, sweep):
        return False
    if workload.effective_execution != ref.effective_execution:
        return False
    if (
        workload.effective_host_table_hbm_overrides
        != ref.effective_host_table_hbm_overrides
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
        batch=ref.batch,
        isl=ref.isl,
        osl=ref.osl,
        context=ref.context,
        prefix_hit_rate=ref.prefix_hit_rate,
        spec_tokens=ref.spec_tokens,
        chunk_size=ref.chunk_size,
        microbatches=ref.microbatches,
        batch_explicit=ref.batch_explicit,
        tp=ref.tp,
        ep=ref.ep,
        dp=ref.dp,
        pp=ref.pp,
        dcp=ref.dcp,
        pcp=ref.pcp,
        layer_groups=ref.layer_groups,
        moe_mode=ref.moe_mode,
        moe_mode_explicit=ref.moe_mode_explicit,
        execution=ref.execution,
        layout_execution=ref.layout_execution,
        host_table_hbm_overrides=ref.host_table_hbm_overrides,
        layout_host_table_hbm_overrides=ref.layout_host_table_hbm_overrides,
        vmem_budget_mib=ref.vmem_budget_mib
        if math.isclose(vmem, ref_vmem, rel_tol=0.0, abs_tol=1e-6)
        else workload.vmem_budget_mib,
    )
    return normalized == ref


def _dispatch_post_route(
    state: _WorkbenchServerState, route: str, body: Mapping[str, object]
) -> tuple[HTTPStatus, dict[str, object]]:
    """Route a decoded JSON POST payload to the matching Python advisor API."""
    if route == "/api/advise":
        active_measurements, active_sweep = state.snapshot()
        default_layout = _default_layout_for_phase(active_sweep, body)
        workload = _workload_with_server_defaults(
            body, state.base_workload, default_layout
        )
        return HTTPStatus.OK, evaluate_workbench_payload(
            state.profile,
            workload,
            state.chip_spec,
            measurements=active_measurements,
        )
    if route == "/api/phase_map":
        active_measurements, active_sweep = state.snapshot()
        default_layout = _default_layout_for_phase(active_sweep, body)
        workload = _workload_with_server_defaults(
            body, state.base_workload, default_layout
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
    if route == "/api/calibrate":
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
        raw_pp = body.get("pp")
        if raw_pp is not None and (type(raw_pp) is not int or raw_pp < 1):
            msg = f"pp must be >= 1, got {raw_pp!r}"
            raise errors.MegakernelConfigError(msg)
        raw_phase = body.get("phase")
        explicit_phase: Phase | None = (
            cast("Phase", opt_enum_field(body, "phase", DEFAULT_PHASE, get_args(Phase)))
            if raw_phase is not None
            else None
        )
        new_measurements, calibrated_payload = _calibrate_uploaded_bytes(
            state,
            filename,
            raw_bytes,
            pp=raw_pp,
            explicit_phase=explicit_phase,
        )
        return HTTPStatus.OK, state.commit_calibration(
            new_measurements, calibrated_payload
        )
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
) -> ThreadingHTTPServer:
    """Create a loopback-bound `ThreadingHTTPServer` for the workbench."""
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
        webbrowser.open(url)
    try:
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    finally:
        server.server_close()
    return 0
