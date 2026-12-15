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
"""AgentX result loading and GPU reference curve speed gating."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import agentx_points  # noqa: E402
import baseline_policy  # noqa: E402
import bench_metrics  # noqa: E402
from baseline_policy import FLOAT_EPSILON  # noqa: E402

AGENTX_ARG_NAMES = frozenset({"agentx_gpu_reference", "min_gpu_ratio"})


def add_agentx_args(parser: argparse.ArgumentParser) -> None:
    """Register AgentX GPU reference speed gate CLI flags on `parser`."""
    parser.add_argument(
        "--agentx-gpu-reference",
        type=Path,
        default=None,
        help="Perf check mode: JSON of {p90_interactivity, out_tok_s_per_gpu} points.",
    )
    parser.add_argument(
        "--min-gpu-ratio",
        type=float,
        default=None,
        help="Perf check mode: minimum fraction of interpolated GPU AgentX throughput "
        "required per physical chip. Advisory when omitted.",
    )


class AgentxPoint(NamedTuple):
    key: str
    concurrency: int
    output_tok_s_total: float
    p90_interactivity: float
    invalid_reason: str | None = None
    completion_failure: str | None = None


class GpuReferencePoint(NamedTuple):
    p90_interactivity: float
    out_tok_s_per_gpu: float


class AgentxGpuRow(NamedTuple):
    key: str
    p90_interactivity: float
    actual_per_chip: float
    gpu_ref_per_gpu: float | None
    ratio: float | None
    status: str
    invalid_reason: str | None = None
    completion_failure: str | None = None


@dataclasses.dataclass(frozen=True)
class AgentxGpuCheckResult:
    """Outcome of an AgentX GPU reference speed check."""

    config_name: str
    rows: list[AgentxGpuRow]
    ref_range: tuple[float, float]
    out_of_range_failed: bool = False

    @property
    def failed_rows(self) -> list[AgentxGpuRow]:
        return [r for r in self.rows if r.status.startswith("FAIL")]

    def __bool__(self) -> bool:
        return bool(self.failed_rows) or self.out_of_range_failed


def _aiperf_avg(data: dict[str, Any], metric: str) -> float | None:
    block = data.get(metric)
    if isinstance(block, dict):
        return baseline_policy.finite_number(block.get("avg"))
    return baseline_policy.finite_number(block)


def _parse_agentx_metrics(
    path: Path, data: dict[str, Any], *, allow_missing: bool = False
) -> tuple[float, float]:
    output_tput = agentx_points.dotted_get(
        data, agentx_points.AGGREGATE_OUTPUT_TPUT_PATH
    )
    if output_tput is None:
        output_tput = _aiperf_avg(data, "output_token_throughput")
    if output_tput is None:
        output_tput = baseline_policy.finite_number(data.get("output_throughput"))

    p90_intvty = agentx_points.dotted_get(data, agentx_points.AGGREGATE_P90_INTVTY_PATH)
    if p90_intvty is None:
        p90_intvty = baseline_policy.finite_number(data.get("p90_interactivity"))
    if p90_intvty is None:
        p90_intvty = bench_metrics.interactivity(data.get("p90_tpot_ms"))
    if p90_intvty is None:
        p90_intvty = baseline_policy.finite_number(
            bench_metrics.agentx_derived_metrics(data).get("p90_intvty")
        )

    if output_tput is None or output_tput < 0 or p90_intvty is None or p90_intvty <= 0:
        if allow_missing:
            return max(output_tput or 0.0, 0.0), max(p90_intvty or 0.0, 0.0)
        if p90_intvty is None and isinstance(data.get("inter_token_latency"), dict):
            unit = data["inter_token_latency"].get("unit")
            if unit != "ms":
                raise ValueError(
                    f"{path}: inter_token_latency requires unit 'ms', got {unit!r}"
                )
        raise ValueError(
            f"{path}: AgentX result requires non-negative output throughput "
            "and positive P90 interactivity"
        )
    return output_tput, p90_intvty


def _agentx_invalid_reason(
    *, has_timeout: bool, was_cancelled: bool, missing_results: bool = False
) -> str | None:
    """Unified precedence: HARD_TIMEOUT > was_cancelled=true > no result file."""
    if has_timeout:
        return "HARD_TIMEOUT"
    if was_cancelled:
        return "was_cancelled=true"
    if missing_results:
        return "no result file"
    return None


class _CompletionCheck(NamedTuple):
    has_counts: bool
    failure: str | None
    zero_success: bool = False


def _extract_aiperf_count(
    data: dict[str, Any], field: str
) -> tuple[bool, float | None]:
    """Return `(present, value)` for an aiperf request count block or number.

    `present` is False when `field` is absent or its value / `avg` is None.
    When `present` is True and the value is non-numeric, non-finite, or
    negative, `value` is None.
    """
    if field not in data or data[field] is None:
        return False, None
    raw = data[field]
    if isinstance(raw, dict):
        if raw.get("avg") is None:
            return False, None
        val = baseline_policy.finite_number(raw.get("avg"))
    else:
        val = baseline_policy.finite_number(raw)
    if val is None or val < 0:
        return True, None
    return True, val


def _check_aiperf_completion(data: dict[str, Any]) -> _CompletionCheck:
    """Check completion floor on an aiperf export."""
    req_present, successes = _extract_aiperf_count(data, "request_count")
    err_present, errors = _extract_aiperf_count(data, "error_request_count")
    comp_present, completed_total = _extract_aiperf_count(
        data, "completed_request_count"
    )
    if not req_present and not err_present and not comp_present:
        return _CompletionCheck(False, "missing request_count")
    if req_present and successes is None:
        return _CompletionCheck(
            True, f"invalid request_count ({data.get('request_count')!r})"
        )
    if err_present and errors is None:
        return _CompletionCheck(
            True,
            f"invalid error_request_count ({data.get('error_request_count')!r})",
        )
    if comp_present and completed_total is None:
        return _CompletionCheck(
            True,
            "invalid completed_request_count "
            f"({data.get('completed_request_count')!r})",
        )
    ok = successes if successes is not None else 0.0
    err = errors if errors is not None else 0.0
    total = ok + err
    if completed_total is not None:
        total = max(completed_total, total)
    return _CompletionCheck(
        True,
        baseline_policy.check_completion_floor(ok, total),
        zero_success=ok == 0.0,
    )


def _check_aggregate_completion(data: dict[str, Any]) -> _CompletionCheck:
    """Check completion on an InferenceX aggregate using `request_accounting`."""
    if "request_accounting" not in data:
        return _CompletionCheck(False, "missing request_accounting")
    acct = data["request_accounting"]
    if not isinstance(acct, dict):
        return _CompletionCheck(True, f"invalid request_accounting ({acct!r})")
    raw_ok = (
        data["num_requests_successful"]
        if "num_requests_successful" in data
        else acct.get("records_profiled")
    )
    ok = baseline_policy.finite_number(raw_ok)
    if ok is None or ok < 0:
        return _CompletionCheck(True, f"invalid num_requests_successful ({raw_ok!r})")
    if "records_error_dropped" not in acct:
        return _CompletionCheck(
            True, "missing request_accounting.records_error_dropped"
        )
    raw_err = acct["records_error_dropped"]
    errors = baseline_policy.finite_number(raw_err)
    if errors is None or errors < 0:
        return _CompletionCheck(True, f"invalid records_error_dropped ({raw_err!r})")
    return _CompletionCheck(
        True,
        baseline_policy.check_completion_floor(ok, ok + errors),
        zero_success=ok == 0.0,
    )


def _resolve_point_completion(
    agg_data: dict[str, Any] | None,
    export_data: dict[str, Any] | None,
) -> tuple[str | None, bool]:
    """Return `(completion_failure, zero_success)` for one clean AgentX point."""
    agg = (
        _check_aggregate_completion(agg_data)
        if agg_data is not None
        else _CompletionCheck(False, None)
    )
    exp = (
        _check_aiperf_completion(export_data)
        if export_data is not None
        else _CompletionCheck(False, None)
    )
    zero_success = agg.zero_success or exp.zero_success
    if agg.has_counts and agg.failure is not None:
        return agg.failure, zero_success
    if exp.has_counts and exp.failure is not None:
        return exp.failure, zero_success
    if agg.has_counts or exp.has_counts:
        return None, False
    return agg.failure or exp.failure or "missing request completion counts", False


def _load_json_allowing_timeout(
    path: Path, *, has_timeout: bool
) -> dict[str, Any] | None:
    if not has_timeout:
        return baseline_policy.load_json_object(path)
    try:
        return baseline_policy.load_json_object(path)
    except ValueError:
        return None


def load_agentx_results(results_dir: Path) -> list[AgentxPoint]:
    """Load AgentX points discovered by `agentx_points.discover_agentx_points`."""
    points: list[AgentxPoint] = []
    for discovered in agentx_points.discover_agentx_points(
        results_dir, include_conc_dirs=True
    ):
        has_timeout = discovered.hard_timeout
        export_data = (
            _load_json_allowing_timeout(discovered.export_path, has_timeout=has_timeout)
            if discovered.export_path is not None
            else None
        )
        agg_data = (
            _load_json_allowing_timeout(
                discovered.aggregate_path, has_timeout=has_timeout
            )
            if discovered.aggregate_path is not None
            else None
        )
        was_cancelled = bool(
            (export_data is not None and export_data.get("was_cancelled") is True)
            or (agg_data is not None and agg_data.get("was_cancelled") is True)
        )
        missing_results = (
            discovered.aggregate_path is None and discovered.export_path is None
        )
        reason = _agentx_invalid_reason(
            has_timeout=has_timeout,
            was_cancelled=was_cancelled,
            missing_results=missing_results,
        )

        if reason is not None:
            completion_failure, zero_success = None, False
        else:
            completion_failure, zero_success = _resolve_point_completion(
                agg_data, export_data
            )

        if discovered.aggregate_path is not None:
            metric_path = discovered.aggregate_path
            metric_data = agg_data
        else:
            metric_path = discovered.export_path
            metric_data = export_data

        if metric_data is None or metric_path is None:
            output_tput, p90_intvty = 0.0, 0.0
        else:
            output_tput, p90_intvty = _parse_agentx_metrics(
                metric_path,
                metric_data,
                allow_missing=(reason is not None or zero_success),
            )

        points.append(
            AgentxPoint(
                discovered.key,
                discovered.concurrency,
                output_tput,
                p90_intvty,
                reason,
                completion_failure,
            )
        )
    return points


def load_agentx_points_checked(results_dir: Path) -> list[AgentxPoint]:
    """Load AgentX points or raise ValueError when none exist under results_dir."""
    points = load_agentx_results(results_dir)
    if not points:
        raise ValueError(
            "no AgentX result files (conc_<N>/.../profile_export_aiperf.json or "
            f"<label>_c<N>.json) found under {results_dir}"
        )
    return points


def load_gpu_reference(path: Path) -> list[GpuReferencePoint]:
    """Load GPU `(p90_interactivity, out_tok_s_per_gpu)` points sorted by x.

    Accepts a list or {"points": [...]} object.
    """
    try:
        raw = json.loads(
            path.read_text(), parse_constant=baseline_policy.reject_json_constant
        )
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read GPU reference {path}: {e}") from e
    items = raw.get("points") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} must be a non-empty list of reference points")
    points: list[GpuReferencePoint] = []
    seen_x: set[float] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{path}[{idx}] must be an object")
        x = baseline_policy.positive_number(
            item.get("p90_interactivity"), f"{path}[{idx}].p90_interactivity"
        )
        y = baseline_policy.positive_number(
            item.get("out_tok_s_per_gpu"), f"{path}[{idx}].out_tok_s_per_gpu"
        )
        if x in seen_x:
            raise ValueError(f"{path}: duplicate p90_interactivity {x}")
        seen_x.add(x)
        points.append(GpuReferencePoint(x, y))
    sorted_points = sorted(points, key=lambda p: p.p90_interactivity)
    for lo, hi in zip(sorted_points, sorted_points[1:]):
        if hi.out_tok_s_per_gpu > lo.out_tok_s_per_gpu:
            raise ValueError(
                f"{path}: out_tok_s_per_gpu must not increase as "
                f"p90_interactivity rises ({lo.p90_interactivity:g} -> "
                f"{lo.out_tok_s_per_gpu:g}, {hi.p90_interactivity:g} -> "
                f"{hi.out_tok_s_per_gpu:g})"
            )
    return sorted_points


def interpolate_gpu_reference(
    reference: Sequence[GpuReferencePoint], p90_interactivity: float
) -> float | None:
    """Return GPU `out_tok_s_per_gpu` at `p90_interactivity`, or None if above range.

    Linearly interpolates across `reference` (sorted ascending by
    `p90_interactivity`). Points below the curve's lowest interactivity clamp to
    `reference[0].out_tok_s_per_gpu` (a conservative lower bound on a
    throughput-vs-interactivity curve), while points above the highest
    interactivity return None so callers skip them.
    """
    if not reference or not math.isfinite(p90_interactivity) or p90_interactivity <= 0:
        return None
    if p90_interactivity > reference[-1].p90_interactivity + FLOAT_EPSILON:
        return None
    if p90_interactivity <= reference[0].p90_interactivity + FLOAT_EPSILON:
        return reference[0].out_tok_s_per_gpu
    if abs(p90_interactivity - reference[-1].p90_interactivity) <= FLOAT_EPSILON:
        return reference[-1].out_tok_s_per_gpu
    for lo, hi in zip(reference, reference[1:]):
        if lo.p90_interactivity <= p90_interactivity <= hi.p90_interactivity:
            span = hi.p90_interactivity - lo.p90_interactivity
            weight = (p90_interactivity - lo.p90_interactivity) / span
            return lo.out_tok_s_per_gpu + weight * (
                hi.out_tok_s_per_gpu - lo.out_tok_s_per_gpu
            )
    return None


def _format_agentx_status(
    *,
    min_ratio: float | None,
    tput_ok: bool,
    completion_failure: str | None,
    clamped_to_min: bool,
) -> str:
    if min_ratio is None:
        return "ADVISORY (clamped to min)" if clamped_to_min else "ADVISORY"
    tags: list[str] = []
    if completion_failure is not None:
        if not tput_ok:
            tags.append("throughput")
        tags.append("incomplete")
    if clamped_to_min:
        tags.append("clamped to min")
    base = "PASS" if (tput_ok and completion_failure is None) else "FAIL"
    return f"{base} ({', '.join(tags)})" if tags else base


def check_agentx_gpu(
    points: Sequence[AgentxPoint],
    reference: Sequence[GpuReferencePoint],
    num_chips: int,
    config_name: str,
    *,
    min_ratio: float | None = None,
) -> AgentxGpuCheckResult:
    """Compare AgentX per-chip output throughput against GPU reference points."""
    if not reference:
        raise ValueError("GPU reference must be non-empty")

    rows: list[AgentxGpuRow] = []
    checked_count = 0
    min_ref_x = reference[0].p90_interactivity
    for point in points:
        actual_per_chip = point.output_tok_s_total / num_chips
        if point.invalid_reason is not None:
            gpu_ref = (
                interpolate_gpu_reference(reference, point.p90_interactivity)
                if point.p90_interactivity > 0
                else None
            )
            ratio = actual_per_chip / gpu_ref if gpu_ref is not None else None
            prefix = "ADVISORY" if min_ratio is None else "FAIL"
            rows.append(
                AgentxGpuRow(
                    point.key,
                    point.p90_interactivity,
                    actual_per_chip,
                    gpu_ref,
                    ratio,
                    f"{prefix} ({point.invalid_reason})",
                    invalid_reason=point.invalid_reason,
                )
            )
            continue
        gpu_ref = interpolate_gpu_reference(reference, point.p90_interactivity)
        if gpu_ref is None:
            if point.completion_failure is not None:
                if min_ratio is not None:
                    rows.append(
                        AgentxGpuRow(
                            point.key,
                            point.p90_interactivity,
                            actual_per_chip,
                            None,
                            None,
                            "FAIL (incomplete)",
                            completion_failure=point.completion_failure,
                        )
                    )
                    continue
                if point.p90_interactivity <= 0:
                    rows.append(
                        AgentxGpuRow(
                            point.key,
                            point.p90_interactivity,
                            actual_per_chip,
                            None,
                            None,
                            "ADVISORY (incomplete)",
                        )
                    )
                    continue
            rows.append(
                AgentxGpuRow(
                    point.key,
                    point.p90_interactivity,
                    actual_per_chip,
                    None,
                    None,
                    "SKIP (above range)",
                )
            )
            continue
        checked_count += 1
        ratio = actual_per_chip / gpu_ref
        clamped_to_min = point.p90_interactivity < min_ref_x - FLOAT_EPSILON
        completion_failure = point.completion_failure if min_ratio is not None else None
        tput_ok = min_ratio is None or ratio + FLOAT_EPSILON >= min_ratio
        status = _format_agentx_status(
            min_ratio=min_ratio,
            tput_ok=tput_ok,
            completion_failure=completion_failure,
            clamped_to_min=clamped_to_min,
        )
        rows.append(
            AgentxGpuRow(
                point.key,
                point.p90_interactivity,
                actual_per_chip,
                gpu_ref,
                ratio,
                status,
                completion_failure=completion_failure,
            )
        )

    mode_desc = (
        "advisory" if min_ratio is None else f"min ratio: {min_ratio * 100:.2f}%"
    )
    print(
        f"\n## AgentX GPU reference speed check (`{config_name}`, "
        f"{num_chips} physical chips, {mode_desc})\n"
    )
    print("| point | p90 intvty | actual/chip | gpu ref/gpu | % of gpu | status |")
    print("|---|---:|---:|---:|---:|---|")
    for row in rows:
        ref_str = "-" if row.gpu_ref_per_gpu is None else f"{row.gpu_ref_per_gpu:.2f}"
        pct_str = "-" if row.ratio is None else f"{row.ratio * 100:.2f}%"
        print(
            f"| `{row.key}` | {row.p90_interactivity:.2f} | "
            f"{row.actual_per_chip:.2f} | {ref_str} | {pct_str} | {row.status} |"
        )
    print()

    ref_range = (reference[0].p90_interactivity, reference[-1].p90_interactivity)
    has_row_failures = any(r.status.startswith("FAIL") for r in rows)
    out_of_range_failed = (
        min_ratio is not None
        and bool(rows)
        and checked_count == 0
        and not has_row_failures
    )
    return AgentxGpuCheckResult(config_name, rows, ref_range, out_of_range_failed)


def format_agentx_failures(result: AgentxGpuCheckResult, min_ratio: float) -> list[str]:
    """Build stderr FAILED diagnostic lines for a failing AgentX GPU gate."""
    lines: list[str] = []
    for row in result.failed_rows:
        if row.invalid_reason is not None:
            lines.append(
                f"FAILED: config={result.config_name} point={row.key} "
                f"metric=out_tok_s_per_chip measured=invalid "
                f"({row.invalid_reason}) "
                f"target>={min_ratio * 100:.2f}% of GPU reference"
            )
            continue
        if (
            row.gpu_ref_per_gpu is not None
            and row.ratio is not None
            and row.ratio + FLOAT_EPSILON < min_ratio
        ):
            min_target = row.gpu_ref_per_gpu * min_ratio
            lines.append(
                f"FAILED: config={result.config_name} point={row.key} "
                "metric=out_tok_s_per_chip@"
                f"p90_interactivity={row.p90_interactivity:.2f} "
                f"measured={row.actual_per_chip:.2f} tok/s/chip "
                f"({row.ratio * 100:.2f}%) "
                f"target>={min_target:.2f} tok/s/chip "
                f"({min_ratio * 100:.2f}% of {row.gpu_ref_per_gpu:.2f})"
            )
        if row.completion_failure is not None:
            lines.append(
                f"FAILED: config={result.config_name} point={row.key} "
                f"metric=completed {row.completion_failure}"
            )
    if result.out_of_range_failed:
        _, hi_x = result.ref_range
        lines.append(
            f"FAILED: config={result.config_name} "
            "metric=out_tok_s_per_chip measured=0 gated points "
            f"(all above max p90_interactivity={hi_x:.2f})"
        )
    return lines
