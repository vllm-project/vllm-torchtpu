#!/usr/bin/env python3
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
"""Compare results against a baseline (perf or lm-eval).

Usage:
    check_regression.py --mode <perf|eval> --results-dir <dir> --baseline <baseline.json> [--tolerance 0.05]
    check_regression.py --eval <manifest.yaml> --results-dir <dir> [--output-json <gate_result.json>] [--repo-root <dir>]
    check_regression.py --mode perf --results-dir <dir> --roofline-targets <targets.json> --config-name <config> [--chips <N>] [--min-roofline-ratio 0.04]
    check_regression.py --mode perf --results-dir <dir> --agentx-gpu-reference <gpu.json> --chips <N> [--min-gpu-ratio 0.8]
    check_regression.py --mode <perf|eval> --calibrate --results-dir <dir> [<dir2> ...]
    check_regression.py --calibrate --eval <manifest.yaml> [--load <load>]
        [--gate-ttft-max-concurrency <N>] --results-dir <dir> [--results-dir <dir2> ...]
    check_regression.py --mode update [--baseline <new.json>] [--previous-baseline <old.json>]
"""  # noqa: E501

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import agentx_gate  # noqa: E402
import agentx_points  # noqa: E402
import baseline_policy  # noqa: E402
import roofline_gate  # noqa: E402
from baseline_policy import COMPLETION_FLOOR_RATIO, FLOAT_EPSILON  # noqa: E402

if TYPE_CHECKING:
    from validate_evals import ContractPaths, EvalCheckSpec, EvalManifest, LoadSpec

RESULT_FILENAME_RE = agentx_points.SPEED_GRID_FILENAME_RE


class Metric(NamedTuple):
    result_field: str
    baseline_field: str
    direction: str
    legacy_baseline_fields: tuple[str, ...] = ()


GATED_METRICS = [
    # Gated only when the baseline entry carries the field. Under closed-loop
    # load beyond the prefill-admission capacity (DP x max-num-batched-tokens
    # / prompt-len), median TTFT is queue-position arithmetic, not a latency
    # signal, and swings up to ~40% run to run on identical code — calibrate
    # with --gate-ttft-max-concurrency to omit it for such cells.
    Metric("median_ttft_ms", "median_ttft_ms", "lower_is_better"),
    Metric("median_tpot_ms", "median_tpot_ms", "lower_is_better"),
    Metric("total_token_throughput", "total_token_throughput", "higher_is_better"),
    Metric(
        "output_throughput",
        "output_token_throughput",
        "higher_is_better",
        ("output_throughput",),
    ),
]

ACC_KEYS = (
    "exact_match,strict_match",
    "exact_match,custom-extract",
    "exact_match,flexible-extract",
    "acc,none",
    "exact_match,none",
    "acc_norm,none",
    "pass@1,create_test",
    "pass_at_1,create_test",
    "pass_at_1,none",
)

# The tasks that eval calibration selects when --task-filter is not given.
DEFAULT_TASK_FILTER = (
    "mmlu_llama",
    "mmlu_llama_humanities",
    "mmlu_llama_stem",
    "mmlu_llama_social_sciences",
    "mmlu_llama_other",
    "mmlu_pro",
    "humaneval_plus_tpu",
    "mbpp_plus_tpu",
)


def stderr_key(metric: str) -> str:
    base, sep, filter_ = metric.partition(",")
    if base.endswith("_stderr"):
        return metric
    return f"{base}_stderr{sep}{filter_}"


# The gate compares two independent runs, so the noisy quantity is their
# *difference*, whose standard error is hypot(se_baseline, se_run) -- about
# 1.41x a single run's stderr, not 1x. Gating at one raw stderr would still
# fail ~24% of clean reruns on a small benchmark like humaneval_plus (N=164,
# stderr ~2.3pp); scaling the difference's stderr by the one-sided 95%
# critical value puts that at 5% by construction.
Z_ONE_SIDED_95 = 1.645


def key_from_filename(name: str) -> str | None:
    m = RESULT_FILENAME_RE.match(name)
    return m.group(0).removesuffix(".json") if m else None


def load_perf_results(results_dir: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(results_dir.glob("isl*_osl*_c*.json")):
        key = key_from_filename(f.name)
        if key is None:
            continue
        try:
            with f.open() as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            raise ValueError(f"cannot read {f}: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"cannot read {f}: expected a JSON object")
        out[key] = data
    return out


def get_baseline_metric(entry: dict, metric: Metric) -> float | None:
    for field in (metric.baseline_field, *metric.legacy_baseline_fields):
        value = entry.get(field)
        if value is not None:
            return float(value)
    return None


class PerfRow(NamedTuple):
    """One line of the perf regression report table."""

    key: str
    metric: str
    direction: str
    actual: float | None
    baseline: float | None
    ratio: float | None
    status: str


def evaluate_perf_rows(
    results: dict[str, dict],
    baseline: dict[str, dict],
    tolerance: float,
    *,
    fail_on_missing_metric: bool = False,
) -> list[PerfRow]:
    """Compare perf cell metrics against a baseline and return structured rows."""
    rows: list[PerfRow] = []

    keys = sorted(set(baseline) | set(results))
    for key in keys:
        if key not in baseline:
            rows.append(
                PerfRow(
                    key, "(no baseline)", "higher_is_better", None, None, None, "SKIP"
                )
            )
            continue
        if key not in results:
            rows.append(
                PerfRow(
                    key, "(no result)", "higher_is_better", None, None, None, "FAIL"
                )
            )
            continue

        b = baseline[key]
        r = results[key]

        if fail_on_missing_metric:
            baseline_completed = baseline_policy.finite_number(b.get("completed"))
            raw_completed = r.get("completed")
            completed = baseline_policy.finite_number(raw_completed)
            if baseline_completed is not None and baseline_completed > 0:
                if completed is None:
                    if raw_completed is not None:
                        raise ValueError(
                            f"non-finite or invalid completed count for {key}"
                        )
                    rows.append(
                        PerfRow(
                            key,
                            "completed",
                            "higher_is_better",
                            None,
                            baseline_completed,
                            None,
                            "FAIL",
                        )
                    )
                else:
                    ratio = completed / baseline_completed
                    if ratio < COMPLETION_FLOOR_RATIO:
                        rows.append(
                            PerfRow(
                                key,
                                "completed",
                                "higher_is_better",
                                completed,
                                baseline_completed,
                                ratio,
                                "FAIL",
                            )
                        )
        else:
            legacy_base_completed = b.get("completed")
            legacy_completed = r.get("completed")
            if (
                legacy_base_completed is not None
                and legacy_completed is not None
                and legacy_base_completed > 0
            ):
                ratio = legacy_completed / legacy_base_completed
                if ratio < COMPLETION_FLOOR_RATIO:
                    rows.append(
                        PerfRow(
                            key,
                            "completed",
                            "higher_is_better",
                            float(legacy_completed),
                            float(legacy_base_completed),
                            ratio,
                            "FAIL",
                        )
                    )

        for metric in GATED_METRICS:
            raw_actual = r.get(metric.result_field)
            base = get_baseline_metric(b, metric)
            if base is None or base == 0:
                actual_val = (
                    baseline_policy.finite_number(raw_actual)
                    if fail_on_missing_metric
                    else (float(raw_actual) if raw_actual is not None else None)
                )
                rows.append(
                    PerfRow(
                        key,
                        metric.baseline_field,
                        metric.direction,
                        actual_val,
                        float(base) if base is not None else None,
                        None,
                        "SKIP",
                    )
                )
                continue
            if fail_on_missing_metric:
                if not math.isfinite(base):
                    raise ValueError(
                        f"non-finite baseline metric for {key}.{metric.baseline_field}"
                    )
                actual_val = baseline_policy.finite_number(raw_actual)
                if actual_val is None:
                    if raw_actual is not None:
                        raise ValueError(
                            f"non-finite or invalid metric for "
                            f"{key}.{metric.baseline_field}"
                        )
                    rows.append(
                        PerfRow(
                            key,
                            metric.baseline_field,
                            metric.direction,
                            None,
                            base,
                            None,
                            "FAIL",
                        )
                    )
                    continue
            else:
                if raw_actual is None:
                    rows.append(
                        PerfRow(
                            key,
                            metric.baseline_field,
                            metric.direction,
                            None,
                            base,
                            None,
                            "SKIP",
                        )
                    )
                    continue
                actual_val = float(raw_actual)
            ratio = actual_val / base
            if metric.direction == "higher_is_better":
                threshold = 1.0 - tolerance
                ok = ratio >= threshold
            else:
                threshold = 1.0 + tolerance
                ok = ratio <= threshold
            status = "PASS" if ok else "FAIL"
            rows.append(
                PerfRow(
                    key,
                    metric.baseline_field,
                    metric.direction,
                    actual_val,
                    base,
                    ratio,
                    status,
                )
            )

    return rows


def print_perf_table(rows: Sequence[PerfRow], tolerance: float) -> None:
    """Print the Markdown perf comparison table for `rows`."""
    print(f"\n## Perf regression check (tolerance: {tolerance * 100:.2f}%)\n")
    print("| key | metric | actual | baseline | actual/base | status |")
    print("|---|---|---:|---:|---:|---|")
    for row in rows:
        actual = row.actual or 0.0
        base = row.baseline or 0.0
        ratio = row.ratio or 0.0
        print(
            f"| `{row.key}` | {row.metric} | {actual:.4g} | "
            f"{base:.4g} | {ratio:.4f} | {row.status} |"
        )
    print()


def check_perf(
    results: dict[str, dict], baseline: dict[str, dict], tolerance: float
) -> int:
    rows = evaluate_perf_rows(results, baseline, tolerance)
    print_perf_table(rows, tolerance)
    return sum(1 for row in rows if row.status == "FAIL")


def calibrate_perf(
    results_dirs: list[Path], gate_ttft_max_concurrency: int | None = None
) -> dict[str, dict]:
    collected: dict[str, dict[str, list[float]]] = {}
    num_prompts_by_key: dict[str, int] = {}
    completed_by_key: dict[str, list[int]] = {}
    for d in results_dirs:
        for key, r in load_perf_results(d).items():
            slot = collected.setdefault(key, {})
            for metric in GATED_METRICS:
                if metric.result_field in r:
                    slot.setdefault(metric.baseline_field, []).append(
                        float(r[metric.result_field])
                    )
            if "num_prompts" in r:
                num_prompts_by_key[key] = int(r["num_prompts"])
            if "completed" in r:
                completed_by_key.setdefault(key, []).append(int(r["completed"]))

    baseline = {}
    for key, metrics in collected.items():
        entry = {m: statistics.median(vs) for m, vs in metrics.items()}
        if key in num_prompts_by_key:
            entry["num_prompts"] = num_prompts_by_key[key]
        if key in completed_by_key:
            entry["completed"] = int(statistics.median(completed_by_key[key]))
        # Cells above the concurrency cutoff drop median_ttft_ms so the gate
        # reports SKIP for it (queue-dominated TTFT is not a latency signal).
        if gate_ttft_max_concurrency is not None:
            m = RESULT_FILENAME_RE.match(key + ".json")
            if m and int(m.group(3)) > gate_ttft_max_concurrency:
                entry.pop("median_ttft_ms", None)
        baseline[key] = entry
    return baseline


def find_eval_results_jsons(results_dir: Path) -> list[Path]:
    return list(results_dir.rglob("results_*.json"))


def _load_raw_eval_results(results_dir: Path) -> dict[str, dict]:
    """Read and merge raw `results` mappings from `results_*.json` oldest-first."""
    jsons = find_eval_results_jsons(results_dir)
    if not jsons:
        return {}
    # One results file per lm-eval task; oldest first so a re-run wins.
    raw_results: dict[str, dict] = {}
    for path in sorted(jsons, key=lambda p: p.stat().st_mtime):
        try:
            with path.open() as fh:
                loaded = json.load(fh).get("results") or {}
                if isinstance(loaded, dict):
                    raw_results.update(loaded)
        except (OSError, json.JSONDecodeError) as e:
            print(f"Warning: failed to parse {path}: {e}", file=sys.stderr)
    return raw_results


def _filter_eval_results(raw_results: dict[str, dict]) -> dict[str, dict]:
    """Extract finite numeric accuracy and stderr values, skipping booleans."""
    out: dict[str, dict] = {}
    for task, metrics in raw_results.items():
        if not isinstance(metrics, dict):
            continue
        slot = {}
        for k in ACC_KEYS:
            val = baseline_policy.finite_number(metrics.get(k))
            if val is None:
                continue
            slot[k] = val
            # Only pair a stderr with an accuracy value we actually recorded;
            # an orphan stderr would otherwise make the task look present but
            # metric-less, turning a missing-result FAIL into a silent SKIP.
            err_k = stderr_key(k)
            err_val = baseline_policy.finite_number(metrics.get(err_k))
            if err_val is not None:
                slot[err_k] = err_val
        if slot:
            out[task] = slot
    return out


def load_eval_results(results_dir: Path) -> dict[str, dict]:
    """Read lm-eval results_*.json and map each task to its accuracy/stderr."""
    return _filter_eval_results(_load_raw_eval_results(results_dir))


def _validate_gated_eval_results_finite(
    raw_results: dict[str, dict], baseline: dict[str, dict]
) -> None:
    """Reject non-finite raw accuracy or stderr floats on gated baseline tasks."""
    for task in sorted(baseline):
        b = primary_metric(baseline[task])
        if b is None:
            continue
        metrics = raw_results.get(task)
        if not isinstance(metrics, dict):
            continue
        raw_val = metrics.get(b.name)
        if isinstance(raw_val, float) and not math.isfinite(raw_val):
            raise ValueError(
                f"non-finite accuracy metric: {task} {b.name} is not finite"
            )
        err_k = stderr_key(b.name)
        raw_err = metrics.get(err_k)
        if isinstance(raw_err, float) and not math.isfinite(raw_err):
            raise ValueError(
                f"non-finite accuracy stderr: {task} {err_k} is not finite"
            )


class PrimaryMetric(NamedTuple):
    name: str
    value: float


def primary_metric(entry: dict) -> PrimaryMetric | None:
    for k in ACC_KEYS:
        if k in entry:
            return PrimaryMetric(k, entry[k])
    return None


def primary_stderr(entry: dict, metric_name: str | None = None) -> float | None:
    if metric_name is None:
        m = primary_metric(entry)
        if m is None:
            return None
        metric_name = m.name
    key = stderr_key(metric_name)
    return baseline_policy.finite_number(entry.get(key))


def delta_stderr(
    baseline_entry: dict, results_entry: dict | None, metric_name: str
) -> float:
    """Standard error of (results - baseline) for one metric.

    Both runs contribute noise, so the errors add in quadrature. The two
    sides are not treated alike when one is missing: the baseline's stderr
    sets the scale for both sides, the run's stderr for its own side only.

    - Both report: ``hypot(se_baseline, se_run)``.
    - Run reports none: assume it is as noisy as the baseline, recovering the
      ``sqrt(2) * se_baseline`` form.
    - Baseline reports none: the baseline is treated as exact, giving
      ``hypot(0.0, se_run) == se_run``. The gate still widens off the run's
      measured stderr rather than dropping back to the flat tolerance, but by
      ``1 / sqrt(2)`` less than when the same stderr is on the baseline side.
      Regenerating the baseline with ``--calibrate`` restores the full width.
    - Neither reports: 0.0, and the caller falls back to the flat tolerance
      floor.
    """
    se_baseline = primary_stderr(baseline_entry, metric_name) or 0.0
    se_results = primary_stderr(results_entry or {}, metric_name)
    if se_results is None:
        se_results = se_baseline
    return math.hypot(se_baseline, se_results)


class EvalRow(NamedTuple):
    """One line of the eval report table."""

    task: str
    metric: str
    status: str
    allowed_drop: float
    stderr: float = 0.0
    actual: float = 0.0
    baseline: float = 0.0
    delta: float = 0.0
    # False when the baseline entry carried no recognized accuracy key. Such a
    # row's allowed_drop is just the tolerance floor and says nothing about the
    # task, so it is excluded from the reported range.
    gated: bool = True


@dataclasses.dataclass(frozen=True)
class EvalCheckResult:
    """Outcome of an eval check; truthy when at least one task regressed."""

    rows: list[EvalRow]

    @property
    def failed_rows(self) -> list[EvalRow]:
        return [r for r in self.rows if r.status == "FAIL"]

    @property
    def failed_count(self) -> int:
        return len(self.failed_rows)

    @property
    def allowed_drops(self) -> list[float]:
        return [r.allowed_drop for r in self.rows if r.gated]

    def __bool__(self) -> bool:
        return bool(self.failed_rows)


def format_drop_range(drops: Sequence[float], prefix: str = "") -> str:
    """Render a set of allowed drops as `X.XXpp` or `X.XXpp..Y.YYpp`."""
    lo, hi = min(drops), max(drops)
    if lo == hi:
        return f"{prefix}{lo * 100:.2f}pp"
    return f"{prefix}{lo * 100:.2f}pp..{prefix}{hi * 100:.2f}pp"


def check_eval(
    results: dict[str, dict], baseline: dict[str, dict], tolerance: float
) -> EvalCheckResult:
    rows: list[EvalRow] = []

    # Eval result JSONs include every MMLU subtask even when the baseline only
    # gates aggregate rows. Keep check output focused on the baseline contract.
    for task in sorted(baseline):
        b = primary_metric(baseline[task])
        metric_name = b.name if b else "(unknown)"
        se_delta = (
            delta_stderr(baseline[task], results.get(task), metric_name) if b else 0.0
        )
        allowed_drop = max(tolerance, Z_ONE_SIDED_95 * se_delta)
        defaults = {
            "allowed_drop": allowed_drop,
            "stderr": se_delta,
            "gated": b is not None,
        }

        # The baseline's own metric must be in the results: another accuracy
        # key of the same task is a different quantity, not a fallback.
        if task not in results or (b is not None and b.name not in results[task]):
            rows.append(EvalRow(task, "(no result)", "FAIL", **defaults))
            continue

        if b is None:
            rows.append(EvalRow(task, "(no acc)", "SKIP", **defaults))
            continue

        actual = results[task][b.name]
        delta = actual - b.value
        # Epsilon guards the exactly-at-tolerance case against binary
        # floating-point error (e.g. 0.88 - 0.90 = -0.020000000000000018).
        status = "PASS" if delta >= -allowed_drop - FLOAT_EPSILON else "FAIL"
        rows.append(
            EvalRow(
                task,
                metric_name,
                status,
                actual=actual,
                baseline=b.value,
                delta=delta,
                **defaults,
            )
        )

    result = EvalCheckResult(rows)
    tol_header = format_drop_range(result.allowed_drops or [tolerance], prefix="-")

    print(f"\n## MMLU/eval regression check (tolerance: {tol_header})\n")
    print(
        "| task | metric | actual | baseline | stderr(diff) | allowed drop |"
        " delta | status |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print(
            f"| `{row.task}` | {row.metric} | {row.actual:.4f} | "
            f"{row.baseline:.4f} | {row.stderr:.4f} | {row.allowed_drop:.4f} | "
            f"{row.delta:+.4f} | {row.status} |"
        )
    print()
    return result


def calibrate_eval(
    results_dirs: list[Path], task_filter: set[str] | None
) -> dict[str, dict]:
    """Build an eval baseline as the median of the runs in `results_dirs`.

    Raises ValueError when a run has no selected task or lacks an accuracy
    metric that another run has, so a broken run cannot shrink the baseline or
    shift its median.
    """
    collected: dict[str, dict[str, list[float]]] = {}
    for d in results_dirs:
        run = load_eval_results(d)
        selected = False
        for task, metrics in run.items():
            if task_filter is not None and task not in task_filter:
                continue
            selected = True
            slot = collected.setdefault(task, {})
            for k, v in metrics.items():
                slot.setdefault(k, []).append(float(v))
        if not selected:
            found = ", ".join(sorted(run)) or "none"
            raise ValueError(
                f"no selected eval results under {d} (tasks found: {found}); "
                "--task-filter takes comma-separated tasks or 'all' and defaults "
                f"to {', '.join(DEFAULT_TASK_FILTER)}"
            )

    missing = sorted(
        f"{task} {k}"
        for task, metrics in collected.items()
        for k, vs in metrics.items()
        if k in ACC_KEYS and len(vs) < len(results_dirs)
    )
    if missing:
        raise ValueError(f"not in every run: {'; '.join(missing)}")

    baseline = {}
    for task, metrics in collected.items():
        baseline[task] = {k: statistics.median(vs) for k, vs in metrics.items()}
    return baseline


UPDATE_MODE_ARGS = frozenset({"mode", "baseline", "previous_baseline"})
EVAL_MANIFEST_ARGS = frozenset(
    {
        "eval_manifest",
        "results_dir",
        "output_json",
        "repo_root",
        "accelerator",
        "write_error_json",
        "error_message",
    }
)
CALIBRATE_EVAL_ARGS = frozenset(
    {
        "eval_manifest",
        "calibrate",
        "load",
        "results_dir",
        "repo_root",
        "gate_ttft_max_concurrency",
    }
)
_COMPLETED_ALLOWED_DROP = round(1.0 - COMPLETION_FLOOR_RATIO, 10)
_DEFAULT_BENCH_NUM_PROMPTS = 320


def _import_validate_evals():
    """Import `validate_evals` lazily so non-`--eval` modes need no PyYAML."""
    import validate_evals

    return validate_evals


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".gate_result_")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        os.chmod(tmp_path, 0o644)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_bench_serve_params(
    load_params: dict[str, Any], config_data: dict[str, Any]
) -> list[str]:
    """Compare declared bench_serve load params against results_dir/config.json."""
    mismatches: list[str] = []
    if "isl_osl" in load_params:
        expected_isl_osl = [str(item) for item in load_params["isl_osl"]]
        raw_isl_osl = config_data.get("isl_osl_configs")
        actual_isl_osl = raw_isl_osl.split() if isinstance(raw_isl_osl, str) else []
        if sorted(actual_isl_osl) != sorted(expected_isl_osl):
            mismatches.append(
                f"isl_osl expected {expected_isl_osl!r}, got {actual_isl_osl!r}"
            )
    if "concurrency" in load_params:
        expected_conc = [int(item) for item in load_params["concurrency"]]
        raw_conc = config_data.get("concurrency_options")
        actual_conc: list[int] | None = None
        if isinstance(raw_conc, str):
            try:
                actual_conc = [int(tok) for tok in raw_conc.split()]
            except ValueError:
                actual_conc = None
        if actual_conc is None or sorted(actual_conc) != sorted(expected_conc):
            mismatches.append(
                f"concurrency expected {expected_conc!r}, got {raw_conc!r}"
            )
    if "num_prompts" in load_params:
        expected_prompts = int(load_params["num_prompts"])
        actual_prompts = baseline_policy.finite_number(config_data.get("num_prompts"))
        if actual_prompts is None or int(actual_prompts) != expected_prompts:
            mismatches.append(
                f"num_prompts expected {expected_prompts!r}, "
                f"got {config_data.get('num_prompts')!r}"
            )
    if "random_range_ratio" in load_params:
        expected_ratio = float(load_params["random_range_ratio"])
        actual_ratio = baseline_policy.finite_number(
            config_data.get("random_range_ratio")
        )
        if actual_ratio is None or not math.isclose(
            actual_ratio, expected_ratio, rel_tol=0.0, abs_tol=1e-9
        ):
            mismatches.append(
                f"random_range_ratio expected {expected_ratio!r}, "
                f"got {config_data.get('random_range_ratio')!r}"
            )
    if "temperature" in load_params:
        expected_temp = float(load_params["temperature"])
        actual_temp = baseline_policy.finite_number(
            config_data.get("benchmark_temperature")
        )
        if actual_temp is None or not math.isclose(
            actual_temp, expected_temp, rel_tol=0.0, abs_tol=1e-9
        ):
            mismatches.append(
                f"temperature expected {expected_temp!r}, "
                f"got {config_data.get('benchmark_temperature')!r}"
            )
    return mismatches


def _parse_lm_eval_seed(raw_seed: str) -> tuple[int | None, ...]:
    parts = [part.strip() for part in raw_seed.split(",")]
    parsed: list[int | None] = []
    for part in parts:
        if part.lower() == "none" or part == "":
            parsed.append(None)
        else:
            parsed.append(int(part))
    if len(parsed) == 1:
        return (parsed[0], parsed[0], parsed[0], parsed[0])
    return tuple(parsed)


def _extract_model_arg_int(model_args: Any, key: str) -> int | None:
    if isinstance(model_args, dict):
        val = model_args.get(key)
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, str) and val.strip():
            try:
                return int(val.strip())
            except ValueError:
                return None
        return None
    if isinstance(model_args, str):
        found: int | None = None
        for token in model_args.split(","):
            name, sep, value = token.partition("=")
            if sep and name.strip() == key:
                try:
                    found = int(value.strip())
                except ValueError:
                    return None
        return found
    return None


def _validate_lm_eval_params(
    load_params: dict[str, Any],
    results_dir: Path,
    task: str,
    *,
    require_recorded: bool = False,
) -> list[str]:
    """Compare declared lm_eval params against the results_*.json config.

    A parameter the config does not record is a mismatch with
    `require_recorded`, and is not compared without it.
    """
    jsons = sorted(
        find_eval_results_jsons(results_dir), key=lambda p: p.stat().st_mtime
    )
    matched_cfg: dict[str, Any] | None = None
    for path in jsons:
        try:
            with path.open(encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        results = doc.get("results")
        cfg = doc.get("config")
        if not isinstance(results, dict) or task not in results:
            continue
        if isinstance(cfg, dict):
            matched_cfg = cfg
        elif require_recorded:
            matched_cfg = {}
    if matched_cfg is None:
        return [f"no recorded config for task {task!r}"] if require_recorded else []

    mismatches: list[str] = []
    if "limit" in load_params and (require_recorded or "limit" in matched_cfg):
        expected_limit = float(load_params["limit"])
        actual_limit = baseline_policy.finite_number(matched_cfg.get("limit"))
        if actual_limit is None or not math.isclose(
            actual_limit, expected_limit, rel_tol=0.0, abs_tol=1e-9
        ):
            mismatches.append(
                f"limit expected {load_params['limit']!r}, "
                f"got {matched_cfg.get('limit')!r}"
            )
    if "num_concurrent" in load_params and (
        require_recorded or "model_args" in matched_cfg
    ):
        expected_nc = int(load_params["num_concurrent"])
        actual_nc = _extract_model_arg_int(
            matched_cfg.get("model_args"), "num_concurrent"
        )
        if actual_nc != expected_nc and (require_recorded or actual_nc is not None):
            mismatches.append(
                f"num_concurrent expected {expected_nc!r}, got {actual_nc!r}"
            )
    if "seed" in load_params:
        seed_keys = ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed")
        if require_recorded and not all(k in matched_cfg for k in seed_keys):
            mismatches.append(f"seed expected {load_params['seed']!r}, not recorded")
        elif any(k in matched_cfg for k in seed_keys):
            try:
                expected_seeds = _parse_lm_eval_seed(str(load_params["seed"]))
            except ValueError:
                expected_seeds = ()
            actual_seeds = tuple(matched_cfg.get(k) for k in seed_keys)
            if len(expected_seeds) == 4 and actual_seeds != expected_seeds:
                mismatches.append(
                    f"seed expected {expected_seeds!r}, got {actual_seeds!r}"
                )
    return mismatches


def _build_error_gate_result(
    *,
    eval_id: str,
    engine: str,
    accelerator: str | None,
    message: str,
    schemas_dir: Path | None,
) -> dict[str, Any]:
    validate_evals = _import_validate_evals()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "eval_id": eval_id,
        "engine": engine,
        "accelerator": accelerator,
        "verdict": "ERROR",
        "message": message,
        "checks": [],
    }
    validate_evals.validate_gate_result(payload, schemas_dir=schemas_dir)
    return payload


def _check_tolerance(check: EvalCheckSpec, load_spec: LoadSpec) -> float:
    if check.tolerance is not None:
        return check.tolerance
    if load_spec.runner == "json_schema":
        return 0.0
    return 0.05 if load_spec.kind == "perf" else 0.015


def evaluate_eval_manifest(
    manifest_ref: str,
    results_dir: Path,
    *,
    repo_root: Path | None = None,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """Evaluate every check in an eval manifest and return a gate_result payload."""
    validate_evals = _import_validate_evals()
    contract = validate_evals.load_contract(repo_root)
    manifest_path = validate_evals.resolve_eval_path(manifest_ref, contract)
    manifest = validate_evals.load_eval_manifest(
        manifest_path, schemas_dir=contract.schemas_dir
    )

    detected_accelerator: str | None = None
    if accelerator is not None:
        detected_accelerator = validate_evals.normalize_accelerator(accelerator)

    resolved_checks: list[tuple[Any, Any, float]] = []
    has_active_perf_check = False
    for check in manifest.checks:
        load_path = contract.loads_dir / f"{check.load}.yaml"
        if not load_path.is_file():
            raise ValueError(
                f"{manifest_path}: load {check.load!r} missing at {load_path}"
            )
        load_spec = validate_evals.load_load_spec(
            load_path, schemas_dir=contract.schemas_dir
        )
        validate_evals.validate_check_tolerance(
            load_spec, check, label=str(manifest_path)
        )
        if load_spec.kind == "perf" and check.gate != "off":
            has_active_perf_check = True
        resolved_checks.append((check, load_spec, _check_tolerance(check, load_spec)))

    if has_active_perf_check and manifest.accelerator is None:
        return _build_error_gate_result(
            eval_id=manifest.eval_id,
            engine=manifest.engine,
            accelerator=detected_accelerator,
            message="manifest with active perf check(s) must declare 'accelerator'",
            schemas_dir=contract.schemas_dir,
        )

    if (
        detected_accelerator is not None
        and manifest.accelerator is not None
        and detected_accelerator != manifest.accelerator
    ):
        return _build_error_gate_result(
            eval_id=manifest.eval_id,
            engine=manifest.engine,
            accelerator=detected_accelerator,
            message=(
                f"hardware accelerator mismatch: detected {detected_accelerator!r}, "
                f"manifest requires {manifest.accelerator!r}"
            ),
            schemas_dir=contract.schemas_dir,
        )

    if (
        has_active_perf_check
        and manifest.accelerator is not None
        and detected_accelerator is None
    ):
        return _build_error_gate_result(
            eval_id=manifest.eval_id,
            engine=manifest.engine,
            accelerator=None,
            message=(
                f"hardware accelerator not detected for perf check "
                f"(manifest requires {manifest.accelerator!r})"
            ),
            schemas_dir=contract.schemas_dir,
        )

    config_json_path = results_dir / "config.json"
    config_data: dict[str, Any] | None = None
    if config_json_path.is_file():
        config_data = baseline_policy.load_json_object(
            config_json_path, label="config.json"
        )

    raw_eval_results_cache: dict[str, dict] | None = None
    eval_results_cache: dict[str, dict] | None = None
    perf_results_cache: dict[str, dict] | None = None
    check_entries: list[dict[str, Any]] = []

    for check, load_spec, tolerance in resolved_checks:
        golden_file: Path | None = None
        golden_sha: str | None = None
        if check.golden is not None:
            try:
                golden_file = validate_evals.resolve_golden_path(
                    contract, manifest, load_spec, check.golden
                )
            except ValueError as exc:
                return _build_error_gate_result(
                    eval_id=manifest.eval_id,
                    engine=manifest.engine,
                    accelerator=detected_accelerator,
                    message=str(exc),
                    schemas_dir=contract.schemas_dir,
                )
            if golden_file.is_file():
                golden_sha = validate_evals.git_blob_sha1(golden_file)

        if check.gate == "off":
            check_entries.append(
                {
                    "load": check.load,
                    "kind": load_spec.kind,
                    "runner": load_spec.runner,
                    "gate": check.gate,
                    "status": "SKIP",
                    "golden_path": check.golden,
                    "golden_blob_sha": golden_sha,
                    "tolerance": tolerance,
                    "message": "check gate is off",
                    "metrics": [],
                }
            )
            continue

        if load_spec.runner not in validate_evals.SUPPORTED_FLOW_RUNNERS:
            return _build_error_gate_result(
                eval_id=manifest.eval_id,
                engine=manifest.engine,
                accelerator=detected_accelerator,
                message=(
                    f"unsupported active runner {load_spec.runner!r} for check "
                    f"{check.load!r}"
                ),
                schemas_dir=contract.schemas_dir,
            )

        if load_spec.runner == "bench_serve":
            if config_data is None:
                return _build_error_gate_result(
                    eval_id=manifest.eval_id,
                    engine=manifest.engine,
                    accelerator=detected_accelerator,
                    message=(
                        f"config.json not found in results directory for active "
                        f"bench_serve check {check.load!r}"
                    ),
                    schemas_dir=contract.schemas_dir,
                )
            if load_spec.params:
                mismatches = _validate_bench_serve_params(load_spec.params, config_data)
                if mismatches:
                    return _build_error_gate_result(
                        eval_id=manifest.eval_id,
                        engine=manifest.engine,
                        accelerator=detected_accelerator,
                        message=(
                            f"load params mismatch config.json for {check.load!r}: "
                            + "; ".join(mismatches)
                        ),
                        schemas_dir=contract.schemas_dir,
                    )

        if load_spec.runner == "lm_eval" and load_spec.params:
            lm_mismatches = _validate_lm_eval_params(
                load_spec.params, results_dir, load_spec.suite
            )
            if lm_mismatches:
                return _build_error_gate_result(
                    eval_id=manifest.eval_id,
                    engine=manifest.engine,
                    accelerator=detected_accelerator,
                    message=(
                        f"load params mismatch results for {check.load!r}: "
                        + "; ".join(lm_mismatches)
                    ),
                    schemas_dir=contract.schemas_dir,
                )

        if golden_file is None or not golden_file.is_file():
            check_entries.append(
                {
                    "load": check.load,
                    "kind": load_spec.kind,
                    "runner": load_spec.runner,
                    "gate": check.gate,
                    "status": "MISSING_GOLDEN",
                    "golden_path": check.golden,
                    "golden_blob_sha": None,
                    "tolerance": tolerance,
                    "message": f"golden baseline not found: {check.golden}",
                    "metrics": [],
                }
            )
            continue

        golden_data = baseline_policy.load_json_object(golden_file, label="golden")
        try:
            validate_evals.validate_golden_meta(
                golden_data,
                label=check.golden or golden_file.name,
                manifest=manifest,
                load_spec=load_spec,
                repo_root=contract.repo_root,
            )
        except validate_evals.StaleGoldenParamsError as exc:
            check_entries.append(
                {
                    "load": check.load,
                    "kind": load_spec.kind,
                    "runner": load_spec.runner,
                    "gate": check.gate,
                    "status": "MISSING_GOLDEN",
                    "golden_path": check.golden,
                    "golden_blob_sha": golden_sha,
                    "tolerance": tolerance,
                    "message": str(exc),
                    "metrics": [],
                }
            )
            continue
        except ValueError as exc:
            return _build_error_gate_result(
                eval_id=manifest.eval_id,
                engine=manifest.engine,
                accelerator=detected_accelerator,
                message=str(exc),
                schemas_dir=contract.schemas_dir,
            )

        baseline = baseline_policy.gated_entries(golden_data)

        if load_spec.kind == "accuracy":
            if raw_eval_results_cache is None:
                raw_eval_results_cache = _load_raw_eval_results(results_dir)
                eval_results_cache = _filter_eval_results(raw_eval_results_cache)
            _validate_gated_eval_results_finite(raw_eval_results_cache, baseline)
            if not eval_results_cache:
                check_entries.append(
                    {
                        "load": check.load,
                        "kind": load_spec.kind,
                        "runner": load_spec.runner,
                        "gate": check.gate,
                        "status": "MISSING_RESULT",
                        "golden_path": check.golden,
                        "golden_blob_sha": golden_sha,
                        "tolerance": tolerance,
                        "message": (
                            f"no accuracy result files (results_*.json) found "
                            f"for {check.load}"
                        ),
                        "metrics": [],
                    }
                )
                continue
            eval_res = check_eval(eval_results_cache, baseline, tolerance)
            metrics_out = []
            unknown_key_count = 0
            for row in eval_res.rows:
                missing_res = row.metric == "(no result)"
                unknown_key = row.metric == "(no acc)"
                if unknown_key:
                    unknown_key_count += 1
                    metrics_out.append(
                        {
                            "target": row.task,
                            "metric": row.metric,
                            "direction": "higher_is_better",
                            "actual": None,
                            "golden": None,
                            "delta": None,
                            "ratio": None,
                            "allowed_drop": None,
                            "stderr_diff": None,
                            "status": "FAIL",
                        }
                    )
                    continue
                if not missing_res and not math.isfinite(row.actual):
                    raise ValueError(
                        f"non-finite accuracy metric for {row.task}.{row.metric}"
                    )
                if not math.isfinite(row.stderr) or not math.isfinite(row.allowed_drop):
                    raise ValueError(
                        f"non-finite accuracy tolerance/stderr for {row.task}"
                    )
                metrics_out.append(
                    {
                        "target": row.task,
                        "metric": row.metric,
                        "direction": "higher_is_better",
                        "actual": None if missing_res else row.actual,
                        "golden": row.baseline if row.gated else None,
                        "delta": None if missing_res else row.delta,
                        "ratio": None,
                        "allowed_drop": row.allowed_drop,
                        "stderr_diff": row.stderr,
                        "status": row.status,
                    }
                )
            compared_eval = [
                m
                for m in metrics_out
                if m["status"] in ("PASS", "FAIL") and m["metric"] != "(no acc)"
            ]
            if not compared_eval:
                status = "FAIL"
                msg = "no gated metrics were compared"
            elif eval_res.failed_count > 0:
                if all(r.metric == "(no result)" for r in eval_res.failed_rows):
                    status = "MISSING_RESULT"
                    msg = f"missing accuracy result for {check.load}"
                else:
                    status = "FAIL"
                    tol_str = format_drop_range(
                        [row.allowed_drop for row in eval_res.failed_rows]
                    )
                    msg = f"{eval_res.failed_count} task(s) regressed beyond {tol_str}"
            elif unknown_key_count > 0:
                status = "FAIL"
                msg = (
                    f"{unknown_key_count} golden task(s) had no recognized accuracy key"
                )
            else:
                status = "PASS"
                msg = None
            check_entries.append(
                {
                    "load": check.load,
                    "kind": load_spec.kind,
                    "runner": load_spec.runner,
                    "gate": check.gate,
                    "status": status,
                    "golden_path": check.golden,
                    "golden_blob_sha": golden_sha,
                    "tolerance": tolerance,
                    "message": msg,
                    "metrics": metrics_out,
                }
            )
            continue

        # Perf check
        if perf_results_cache is None:
            perf_results_cache = load_perf_results(results_dir)
        if not perf_results_cache:
            check_entries.append(
                {
                    "load": check.load,
                    "kind": load_spec.kind,
                    "runner": load_spec.runner,
                    "gate": check.gate,
                    "status": "MISSING_RESULT",
                    "golden_path": check.golden,
                    "golden_blob_sha": golden_sha,
                    "tolerance": tolerance,
                    "message": (
                        f"no perf result files (isl*_osl*_c*.json) found "
                        f"for {check.load}"
                    ),
                    "metrics": [],
                }
            )
            continue
        perf_rows = evaluate_perf_rows(
            perf_results_cache, baseline, tolerance, fail_on_missing_metric=True
        )
        print_perf_table(perf_rows, tolerance)
        failed_perf = [row for row in perf_rows if row.status == "FAIL"]
        metrics_out = []
        for row in perf_rows:
            if row.metric == "completed":
                row_allowed_drop: float | None = _COMPLETED_ALLOWED_DROP
            elif row.status == "SKIP":
                row_allowed_drop = None
            else:
                row_allowed_drop = tolerance
            metrics_out.append(
                {
                    "target": row.key,
                    "metric": row.metric,
                    "direction": row.direction,
                    "actual": row.actual,
                    "golden": row.baseline,
                    "delta": (
                        (row.actual - row.baseline)
                        if (row.actual is not None and row.baseline is not None)
                        else None
                    ),
                    "ratio": row.ratio,
                    "allowed_drop": row_allowed_drop,
                    "stderr_diff": None,
                    "status": row.status,
                }
            )
        compared_perf = [m for m in metrics_out if m["status"] in ("PASS", "FAIL")]
        if not compared_perf:
            status = "FAIL"
            msg = "no gated metrics were compared"
        elif failed_perf:
            if all(row.metric == "(no result)" for row in failed_perf):
                status = "MISSING_RESULT"
                msg = f"missing perf result cell(s) for {check.load}"
            else:
                status = "FAIL"
                missing_metric_count = sum(
                    1
                    for row in failed_perf
                    if row.actual is None and row.metric != "(no result)"
                )
                if missing_metric_count == len(failed_perf):
                    msg = (
                        f"{missing_metric_count} gated metric(s) missing from "
                        f"perf result for {check.load}"
                    )
                else:
                    msg = (
                        f"{len(failed_perf)} metric(s) regressed beyond "
                        f"{tolerance * 100:.2f}%"
                    )
        else:
            status = "PASS"
            msg = None
        check_entries.append(
            {
                "load": check.load,
                "kind": load_spec.kind,
                "runner": load_spec.runner,
                "gate": check.gate,
                "status": status,
                "golden_path": check.golden,
                "golden_blob_sha": golden_sha,
                "tolerance": tolerance,
                "message": msg,
                "metrics": metrics_out,
            }
        )

    required_checks = [c for c in check_entries if c["gate"] == "required"]
    if any(
        c["status"] in ("FAIL", "MISSING_RESULT", "MISSING_GOLDEN")
        for c in required_checks
    ):
        verdict = "FAIL"
    elif not required_checks:
        verdict = "NEUTRAL"
    else:
        verdict = "PASS"

    payload: dict[str, Any] = {
        "schema_version": 1,
        "eval_id": manifest.eval_id,
        "engine": manifest.engine,
        "accelerator": detected_accelerator,
        "verdict": verdict,
        "checks": check_entries,
    }
    validate_evals.validate_gate_result(payload, schemas_dir=contract.schemas_dir)
    return payload


def _check_calibration_runs(
    contract: ContractPaths,
    manifest: EvalManifest,
    load_spec: LoadSpec,
    results_dirs: list[Path],
) -> str:
    """Raise unless every run measured this engine, load, and chip; return the chip."""
    validate_evals = _import_validate_evals()
    chip = manifest.accelerator
    for run_dir in results_dirs:
        gate = baseline_policy.load_json_object(run_dir / contract.gate_result_file)
        validate_evals.validate_gate_result(gate, schemas_dir=contract.schemas_dir)
        if gate["verdict"] == "ERROR":
            raise ValueError(f"{run_dir}: run ended in ERROR: {gate.get('message')}")
        if gate.get("engine") != manifest.engine:
            raise ValueError(
                f"{run_dir}: run used engine {gate.get('engine')!r}, "
                f"not {manifest.engine!r}"
            )
        run_chip = gate.get("accelerator")
        if run_chip is None:
            expected_hint = f" (expected {chip!r})" if chip is not None else ""
            raise ValueError(
                f"{run_dir}: run did not record an accelerator chip{expected_hint}"
            )
        if chip not in (None, run_chip):
            raise ValueError(f"{run_dir}: run used chip {run_chip!r}, not {chip!r}")
        chip = run_chip
        matching_checks = [
            check for check in gate["checks"] if check.get("load") == load_spec.load_id
        ]
        if not matching_checks:
            raise ValueError(f"{run_dir}: run has no check {load_spec.load_id!r}")
        if any(check.get("status") == "SKIP" for check in matching_checks):
            raise ValueError(
                f"{run_dir}: check {load_spec.load_id!r} was SKIP and did not "
                "measure this load"
            )
        if load_spec.runner == "bench_serve":
            mismatches = _validate_bench_serve_params(
                load_spec.params,
                baseline_policy.load_json_object(run_dir / "config.json"),
            )
        else:
            mismatches = _validate_lm_eval_params(
                load_spec.params, run_dir, load_spec.suite, require_recorded=True
            )
        if mismatches:
            raise ValueError(
                f"{run_dir}: recorded parameters differ from {load_spec.path}: "
                + "; ".join(mismatches)
            )
    assert chip is not None
    return chip


def _effective_bench_num_prompts(load_spec: LoadSpec, run_dir: Path) -> int:
    """Return expected `num_prompts` from load params, config.json, or default 320."""
    if "num_prompts" in load_spec.params:
        return int(load_spec.params["num_prompts"])
    config_data = baseline_policy.load_json_object(run_dir / "config.json")
    raw_prompts = config_data.get("num_prompts")
    if raw_prompts is None:
        return _DEFAULT_BENCH_NUM_PROMPTS
    num = baseline_policy.positive_number(
        raw_prompts, f"{run_dir}: config.json num_prompts"
    )
    if int(num) != num:
        raise ValueError(
            f"{run_dir}: config.json num_prompts must be an integer, "
            f"got {raw_prompts!r}"
        )
    return int(num)


def _calibrate_perf_load(
    load_spec: LoadSpec,
    results_dirs: list[Path],
    old: dict[str, dict],
    gate_ttft_max_concurrency: int | None,
) -> dict[str, dict]:
    """Return the median of every cell the load declares."""
    params = load_spec.params
    if not {"isl_osl", "concurrency"} <= set(params):
        raise ValueError(f"{load_spec.path}: params must set isl_osl and concurrency")
    cell_specs = [
        ("isl{}_osl{}_c{}".format(*shape.split(":"), concurrency), int(concurrency))
        for shape in params["isl_osl"]
        for concurrency in params["concurrency"]
    ]
    cells = [cell for cell, _ in cell_specs]
    new_cells = [cell for cell in cells if cell not in old]
    if new_cells and gate_ttft_max_concurrency is None:
        raise ValueError(
            f"new cell(s) {', '.join(new_cells)} need --gate-ttft-max-concurrency "
            "(0 leaves TTFT ungated)"
        )
    fields = [metric.result_field for metric in GATED_METRICS]
    num_prompts: dict[str, float] = {}
    for run_dir in results_dirs:
        expected_num_prompts = _effective_bench_num_prompts(load_spec, run_dir)
        run = load_perf_results(run_dir)
        for cell, expected_conc in cell_specs:
            if cell not in run:
                raise ValueError(f"{run_dir}: no result for cell {cell}")
            for field in fields:
                baseline_policy.positive_number(
                    run[cell].get(field), f"{run_dir}: {cell}.{field}"
                )
            actual_conc = baseline_policy.positive_number(
                run[cell].get("max_concurrency"), f"{run_dir}: {cell}.max_concurrency"
            )
            if actual_conc != float(expected_conc):
                raise ValueError(
                    f"{run_dir}: {cell} has max_concurrency "
                    f"{run[cell]['max_concurrency']!r}, expected {expected_conc!r}"
                )
            count = baseline_policy.positive_number(
                run[cell].get("num_prompts"), f"{run_dir}: {cell}.num_prompts"
            )
            if count != float(expected_num_prompts):
                raise ValueError(
                    f"{run_dir}: {cell} has num_prompts "
                    f"{run[cell]['num_prompts']!r}, expected {expected_num_prompts!r}"
                )
            completed = baseline_policy.positive_number(
                run[cell].get("completed"), f"{run_dir}: {cell}.completed"
            )
            floor_err = baseline_policy.check_completion_floor(
                completed, expected_num_prompts
            )
            if floor_err is not None:
                raise ValueError(
                    f"{run_dir}: {cell} failed completion floor: {floor_err}"
                )
            if num_prompts.setdefault(cell, count) != count:
                raise ValueError(
                    f"{run_dir}: {cell} has num_prompts {count}, "
                    f"another run has {num_prompts[cell]}"
                )

    medians = calibrate_perf(results_dirs)
    for cell in set(cells) & set(old):
        for metric in GATED_METRICS:
            if not get_baseline_metric(old[cell], metric):
                del medians[cell][metric.baseline_field]
    new_medians = calibrate_perf(results_dirs, gate_ttft_max_concurrency)
    return {cell: (medians if cell in old else new_medians)[cell] for cell in cells}


def _calibrate_accuracy_load(
    load_spec: LoadSpec, results_dirs: list[Path], old: dict[str, dict]
) -> dict[str, dict]:
    """Return the median of the golden's rows, or of the suite's for a new golden."""
    suite = load_spec.suite
    selected_tasks = set(old) or {
        suite,
        *(t for t in DEFAULT_TASK_FILTER if t.startswith(f"{suite}_")),
    }
    for run_dir in results_dirs:
        raw_run = _load_raw_eval_results(run_dir)
        for task, metrics in raw_run.items():
            if task not in selected_tasks or not isinstance(metrics, dict):
                continue
            for k in ACC_KEYS:
                raw_val = metrics.get(k)
                if isinstance(raw_val, float) and not math.isfinite(raw_val):
                    raise ValueError(f"{run_dir}: {task} {k} is not finite")
                err_k = stderr_key(k)
                raw_err = metrics.get(err_k)
                if isinstance(raw_err, float) and not math.isfinite(raw_err):
                    raise ValueError(f"{run_dir}: {task} {err_k} is not finite")
        loaded_run = load_eval_results(run_dir)
        if not (set(loaded_run) & selected_tasks):
            expected = ", ".join(sorted(selected_tasks))
            found = ", ".join(sorted(loaded_run)) or "none"
            raise ValueError(
                f"{run_dir}: no usable accuracy result for {expected} "
                f"(tasks found: {found})"
            )
    golden = calibrate_eval(results_dirs, selected_tasks)
    missing = sorted((set(old) or {suite}) - set(golden))
    if missing:
        raise ValueError(f"no run has a result for: {', '.join(missing)}")
    return golden


def _check_golden_is_not_shared(
    contract: ContractPaths,
    manifest: EvalManifest,
    load_spec: LoadSpec,
    golden_path: Path,
) -> None:
    """Raise when an eval names `golden_path` for another engine, load, or chip."""
    validate_evals = _import_validate_evals()
    for path in sorted(contract.evals_dir.glob("*.yaml")):
        other = validate_evals.load_eval_manifest(
            path, schemas_dir=contract.schemas_dir
        )
        for check in other.checks:
            if (
                check.golden is None
                or (contract.repo_root / check.golden).resolve() != golden_path
            ):
                continue
            if (
                other.engine != manifest.engine
                or check.load != load_spec.load_id
                or (
                    load_spec.kind == "perf"
                    and other.accelerator != manifest.accelerator
                )
            ):
                raise ValueError(
                    f"{path}: check {check.load!r} on engine {other.engine!r} "
                    f"({other.accelerator}) also names {check.golden}"
                )


def _merged_golden(repo_root: Path, golden_path: Path) -> dict[str, Any] | None:
    """Return the golden before this branch, or None if absent at the merge base."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    try:
        base = git("merge-base", "origin/main", "HEAD").strip()
        rel = golden_path.relative_to(repo_root).as_posix()
        if not git("ls-tree", "--name-only", base, "--", rel).strip():
            return None
        return json.loads(git("show", f"{base}:{rel}"))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or exc
        raise ValueError(
            f"cannot read frozen golden {golden_path} at the merge base with "
            f"origin/main: {detail}"
        ) from exc


def _calibrate_check(
    contract: ContractPaths,
    manifest: EvalManifest,
    check: EvalCheckSpec,
    load_spec: LoadSpec,
    results_dirs: list[Path],
    gate_ttft_max_concurrency: int | None,
) -> tuple[Path, dict[str, Any]]:
    """Build one check's golden from `results_dirs`; return its path and content."""
    validate_evals = _import_validate_evals()
    if check.golden is None:
        raise ValueError(f"{manifest.path}: check {check.load!r} names no golden")
    golden_path = validate_evals.resolve_golden_path(
        contract, manifest, load_spec, check.golden
    )
    _check_golden_is_not_shared(contract, manifest, load_spec, golden_path)
    chip = _check_calibration_runs(contract, manifest, load_spec, results_dirs)

    old: dict[str, Any] = {}
    if golden_path.is_file():
        old = baseline_policy.load_json_object(golden_path, label="golden")
    old_entries = baseline_policy.gated_entries(old)
    if load_spec.kind == "perf":
        entries = _calibrate_perf_load(
            load_spec, results_dirs, old_entries, gate_ttft_max_concurrency
        )
    else:
        entries = _calibrate_accuracy_load(load_spec, results_dirs, old_entries)

    tolerance = _check_tolerance(check, load_spec)
    for run_dir in results_dirs:
        rows: Sequence[PerfRow | EvalRow]
        if load_spec.kind == "perf":
            perf_rows = evaluate_perf_rows(
                load_perf_results(run_dir),
                entries,
                tolerance,
                fail_on_missing_metric=True,
            )
            print_perf_table(perf_rows, tolerance)
            rows = perf_rows
        else:
            rows = check_eval(load_eval_results(run_dir), entries, tolerance).rows
        failed = [f"{row[0]} {row.metric}" for row in rows if row.status == "FAIL"]
        if failed:
            raise ValueError(
                f"{run_dir}: run does not pass against the median of the runs: "
                + ", ".join(failed)
            )

    golden = {
        **entries,
        "_meta": {
            "schema_version": 1,
            "engine": manifest.engine,
            "load": load_spec.load_id,
            "accelerator": chip,
            "params": load_spec.params,
            "runs": len(results_dirs),
        },
    }
    if baseline_policy.POLICY_KEY in old:
        golden[baseline_policy.POLICY_KEY] = old[baseline_policy.POLICY_KEY]
    if baseline_policy.parse_policy(golden).state == baseline_policy.FROZEN:
        violation = baseline_policy.check_baseline_update(
            _merged_golden(contract.repo_root, golden_path), golden
        )
        if violation:
            raise ValueError(f"{golden_path}: {violation}")
    return golden_path, golden


def calibrate_eval_manifest(
    manifest_ref: str,
    results_dirs: list[Path],
    *,
    load_id: str | None = None,
    repo_root: Path | None = None,
    gate_ttft_max_concurrency: int | None = None,
) -> list[Path]:
    """Write the goldens of an eval's checks from repeated runs; return their paths.

    Raises ValueError, with no file written, when any run or golden breaks a rule.
    """
    validate_evals = _import_validate_evals()
    if len({run_dir.resolve() for run_dir in results_dirs}) != len(results_dirs):
        raise ValueError("--results-dir names the same directory more than once")
    contract = validate_evals.load_contract(repo_root)
    manifest = validate_evals.load_eval_manifest(
        validate_evals.resolve_eval_path(manifest_ref, contract),
        schemas_dir=contract.schemas_dir,
    )
    goldens: list[tuple[Path, dict[str, Any]]] = []
    for check in manifest.checks:
        if check.gate == "off" or load_id not in (None, check.load):
            continue
        load_spec = validate_evals.load_load_spec(
            contract.loads_dir / f"{check.load}.yaml", schemas_dir=contract.schemas_dir
        )
        if load_spec.runner == "json_schema":
            continue  # A fixed pass rule, not a measurement.
        if load_spec.runner not in ("bench_serve", "lm_eval"):
            raise ValueError(
                f"{manifest.path}: results of runner {load_spec.runner!r} do not "
                f"record their parameters, so check {check.load!r} cannot be "
                "calibrated; pass --load to calibrate another check"
            )
        goldens.append(
            _calibrate_check(
                contract,
                manifest,
                check,
                load_spec,
                results_dirs,
                gate_ttft_max_concurrency,
            )
        )
    if not goldens:
        raise ValueError(f"{manifest.path}: no check to calibrate")
    for path, golden in goldens:
        _atomic_write_json(path, golden)
    return [path for path, _ in goldens]


def _write_error_gate_json(args: argparse.Namespace) -> int:
    validate_evals = _import_validate_evals()
    try:
        contract = validate_evals.load_contract(args.repo_root)
        manifest_path = validate_evals.resolve_eval_path(args.eval_manifest, contract)
        manifest = validate_evals.load_eval_manifest(
            manifest_path, schemas_dir=contract.schemas_dir
        )
        detected_accelerator: str | None = None
        if args.accelerator is not None:
            detected_accelerator = validate_evals.normalize_accelerator(
                args.accelerator
            )
        payload = _build_error_gate_result(
            eval_id=manifest.eval_id,
            engine=manifest.engine,
            accelerator=detected_accelerator,
            message=args.error_message or "evaluation flow aborted before gate check",
            schemas_dir=contract.schemas_dir,
        )
        _atomic_write_json(args.write_error_json, payload)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_eval_manifest(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> int:
    allowed = CALIBRATE_EVAL_ARGS if args.calibrate else EVAL_MANIFEST_ARGS
    rejected = sorted(
        dest
        for dest, value in vars(args).items()
        if dest not in allowed and value != parser.get_default(dest)
    )
    if rejected:
        flags = ", ".join("--" + dest.replace("_", "-") for dest in rejected)
        selected = "--calibrate --eval" if args.calibrate else "--eval"
        parser.error(f"{flags}: not valid with {selected}")
    if args.calibrate:
        if not args.results_dir:
            parser.error("--results-dir is required with --calibrate --eval")
        try:
            paths = calibrate_eval_manifest(
                args.eval_manifest,
                args.results_dir,
                load_id=args.load,
                repo_root=args.repo_root,
                gate_ttft_max_concurrency=args.gate_ttft_max_concurrency,
            )
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for path in paths:
            print(f"Wrote {path}")
        return 0
    if args.write_error_json is not None:
        return _write_error_gate_json(args)
    if args.error_message is not None:
        parser.error("--error-message requires --write-error-json")
    if len(args.results_dir) != 1:
        parser.error("--results-dir must be given once with --eval")
    effective_accelerator = args.accelerator
    if effective_accelerator is None:
        env_accel = os.environ.get("TPU_ACCELERATOR_TYPE", "").strip()
        if env_accel:
            effective_accelerator = env_accel
    try:
        payload = evaluate_eval_manifest(
            args.eval_manifest,
            args.results_dir[0],
            repo_root=args.repo_root,
            accelerator=effective_accelerator,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.output_json is not None:
        try:
            _atomic_write_json(args.output_json, payload)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    verdict = payload["verdict"]
    if verdict == "ERROR":
        err_msg = payload.get("message") or "gate error"
        print(f"ERROR: eval {payload['eval_id']}: {err_msg}", file=sys.stderr)
        return 2
    if verdict == "FAIL":
        failing = [
            f"{c['load']} ({c['status']})"
            for c in payload["checks"]
            if c["gate"] == "required" and c["status"] != "PASS"
        ]
        print(
            f"FAILED: eval {payload['eval_id']} failed required check(s): "
            f"{', '.join(failing)}",
            file=sys.stderr,
        )
        return 1
    if verdict == "NEUTRAL":
        print(f"NEUTRAL: eval {payload['eval_id']} has no required checks.")
        return 0
    print(f"PASS: eval {payload['eval_id']} passed all required checks.")
    return 0


def _run_update(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.baseline is None and args.previous_baseline is None:
        parser.error("--baseline or --previous-baseline is required in update mode")
    try:
        old = None
        old_label = ""
        if args.previous_baseline is not None:
            old_label = f"--previous-baseline {args.previous_baseline}"
            old = baseline_policy.load_json_object(
                args.previous_baseline, label="--previous-baseline"
            )
        new = None
        new_label = ""
        if args.baseline is not None:
            new_label = f"--baseline {args.baseline}"
            new = baseline_policy.load_json_object(args.baseline, label="--baseline")
        violation = baseline_policy.check_baseline_update(
            old,
            new,
            old_label=old_label,
            new_label=new_label,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    target_path = args.baseline if args.baseline is not None else args.previous_baseline
    assert target_path is not None
    message = baseline_policy.format_update_result(target_path, violation)
    if violation:
        print(message, file=sys.stderr)
        return 1
    print(message)
    return 0


def validate_perf_speed_flags(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Enforce companion-flag requirements for roofline and AgentX speed flags."""
    if args.roofline_targets is None and args.agentx_gpu_reference is None:
        for flag, value in (
            ("--config-name", args.config_name),
            ("--chips", args.chips),
        ):
            if value is not None:
                parser.error(
                    f"{flag} requires --roofline-targets or --agentx-gpu-reference"
                )
    if args.roofline_targets is not None and not args.config_name:
        parser.error("--config-name is required with --roofline-targets")
    if args.min_roofline_ratio is not None and args.roofline_targets is None:
        parser.error("--min-roofline-ratio requires --roofline-targets")
    if args.enforce_unverified_rooflines and args.min_roofline_ratio is None:
        parser.error("--enforce-unverified-rooflines requires --min-roofline-ratio")
    if args.min_gpu_ratio is not None and args.agentx_gpu_reference is None:
        parser.error("--min-gpu-ratio requires --agentx-gpu-reference")


def _run_perf_check(
    parser: argparse.ArgumentParser, args: argparse.Namespace, tolerance: float
) -> int:
    validate_perf_speed_flags(parser, args)

    not_modeled = None
    resolved_roofline: roofline_gate.ResolvedRoofline | None = None
    chips: int | None = None
    gpu_ref: list[agentx_gate.GpuReferencePoint] | None = None
    agentx_points: list[agentx_gate.AgentxPoint] = []
    results: dict[str, dict] = {}
    try:
        if args.roofline_targets is not None or args.agentx_gpu_reference is not None:
            chips = roofline_gate.resolve_physical_chips(args.chips)
        if args.min_roofline_ratio is not None:
            baseline_policy.positive_number(
                args.min_roofline_ratio, "--min-roofline-ratio"
            )
        if args.min_gpu_ratio is not None:
            baseline_policy.positive_number(args.min_gpu_ratio, "--min-gpu-ratio")
        if args.roofline_targets is not None:
            roofline = roofline_gate.load_roofline_targets(args.roofline_targets)
            not_modeled, resolved_roofline = roofline_gate.resolve_roofline_config(
                roofline, args.config_name, chips
            )
        if args.agentx_gpu_reference is not None:
            gpu_ref = agentx_gate.load_gpu_reference(args.agentx_gpu_reference)
            if chips is None:
                raise ValueError("--chips is required with --agentx-gpu-reference")
        # A config that is not modeled only prints a note, which needs no results.
        if args.baseline is not None or resolved_roofline is not None:
            results = load_perf_results(args.results_dir[0])
            if not results:
                raise ValueError(
                    f"no isl*_osl*_c*.json files found in {args.results_dir[0]}"
                )
        if resolved_roofline is not None:
            roofline_gate.validate_roofline_matches(
                results,
                resolved_roofline.cells,
                resolved_roofline.config_name,
                min_ratio=args.min_roofline_ratio,
            )
        if gpu_ref is not None:
            agentx_points = agentx_gate.load_agentx_points_checked(args.results_dir[0])
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    baseline = None
    if args.baseline is not None:
        with args.baseline.open() as fh:
            baseline = baseline_policy.gated_entries(json.load(fh))

    if resolved_roofline is not None:
        roofline_gate.warn_if_chip_count_differs(resolved_roofline)

    failures: list[str] = []
    if baseline is not None:
        perf_failed = check_perf(results, baseline, tolerance)
        if perf_failed:
            failures.append(
                f"FAILED: {perf_failed} metric(s) regressed beyond "
                f"{tolerance * 100:.2f}%"
            )

    roofline_result: roofline_gate.RooflineCheckResult | None = None
    if not_modeled is not None:
        roofline_gate.print_not_modeled_note(args.config_name, not_modeled)
    elif resolved_roofline is not None:
        roofline_result = roofline_gate.check_roofline(
            results,
            resolved_roofline.cells,
            resolved_roofline.config_name,
            resolved_roofline.num_chips,
            min_ratio=args.min_roofline_ratio,
            enforce_unverified=args.enforce_unverified_rooflines,
        )
        if roofline_result:
            assert args.min_roofline_ratio is not None
            failures.extend(
                roofline_gate.format_roofline_failures(
                    roofline_result, args.min_roofline_ratio
                )
            )

    if gpu_ref is not None:
        assert chips is not None
        label = args.config_name or args.results_dir[0].resolve().name
        agentx_result = agentx_gate.check_agentx_gpu(
            agentx_points,
            gpu_ref,
            chips,
            config_name=label,
            min_ratio=args.min_gpu_ratio,
        )
        if agentx_result:
            assert args.min_gpu_ratio is not None
            failures.extend(
                agentx_gate.format_agentx_failures(agentx_result, args.min_gpu_ratio)
            )

    if failures:
        for line in failures:
            print(line, file=sys.stderr)
        return 1
    roofline_gated = roofline_result is not None and any(
        r.status.startswith(("PASS", "FAIL")) for r in roofline_result.rows
    )
    if baseline is not None or roofline_gated or args.min_gpu_ratio is not None:
        print("PASS: all gated metrics within tolerance.")
    else:
        print("PASS: advisory speed checks complete.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["perf", "eval", "update"],
        default=None,
        help="perf or eval gate results against a baseline; update checks "
        "that a baseline file change follows its freeze policy.",
    )
    parser.add_argument(
        "--eval",
        dest="eval_manifest",
        default=None,
        help="Eval manifest ID or path (evals/<id>.yaml) for unified gating.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="With --eval: write unified gate_result.json to this path.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="With --eval: override repository root for manifest resolution.",
    )
    parser.add_argument(
        "--accelerator",
        default=None,
        help="With --eval: detected hardware accelerator chip (e.g. v7x, v6e).",
    )
    parser.add_argument(
        "--write-error-json",
        type=Path,
        default=None,
        help="With --eval: atomically write a schema-valid ERROR gate_result.json.",
    )
    parser.add_argument(
        "--error-message",
        default=None,
        help="With --write-error-json: diagnostic message for the ERROR verdict.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing result files. Repeat for calibrate.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Baseline JSON to compare against. In update mode, omit for a "
        "deleted baseline file.",
    )
    parser.add_argument(
        "--previous-baseline",
        type=Path,
        help="Update mode: the baseline file before the change. Omit for a "
        "new baseline file; pass without --baseline for a deleted baseline "
        "file.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="Allowed deviation (default 0.05 for perf, 0.015 for eval).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Emit baseline JSON to stdout instead of checking. With --eval: "
        "write the golden files of the manifest.",
    )
    parser.add_argument(
        "--load",
        default=None,
        help="With --calibrate --eval: calibrate only the check with this load.",
    )
    parser.add_argument(
        "--task-filter",
        default="",
        help="Comma-separated allow-list of tasks/datasets.",
    )
    parser.add_argument(
        "--gate-ttft-max-concurrency",
        type=int,
        default=None,
        help="Calibrate (perf) only, and with --eval only for cells the golden "
        "does not have yet: omit median_ttft_ms from baseline "
        "entries whose concurrency exceeds this, so TTFT is ungated there. "
        "0 ungates TTFT for every cell.",
    )
    roofline_gate.add_roofline_args(parser)
    agentx_gate.add_agentx_args(parser)
    args = parser.parse_args()

    if args.eval_manifest is not None:
        return _run_eval_manifest(parser, args)

    if args.mode is None:
        parser.error("one of --mode or --eval is required")

    if args.mode == "update":
        # A flag whose value equals its default counts as not given.
        rejected = sorted(
            dest
            for dest, value in vars(args).items()
            if dest not in UPDATE_MODE_ARGS and value != parser.get_default(dest)
        )
        if rejected:
            flags = ", ".join("--" + dest.replace("_", "-") for dest in rejected)
            parser.error(f"{flags}: not valid with --mode update")
        return _run_update(parser, args)

    if args.load is not None:
        parser.error("--load requires --calibrate --eval")
    if args.output_json is not None:
        parser.error("--output-json requires --eval")
    if args.repo_root is not None:
        parser.error("--repo-root requires --eval")
    if args.accelerator is not None:
        parser.error("--accelerator requires --eval")
    if args.write_error_json is not None:
        parser.error("--write-error-json requires --eval")
    if args.error_message is not None:
        parser.error("--error-message requires --eval")

    if args.previous_baseline is not None:
        selected = f"--mode {args.mode}"
        if args.calibrate:
            selected += " --calibrate"
        parser.error(f"--previous-baseline: not valid with {selected}")

    if args.mode != "perf" or args.calibrate:
        rejected = sorted(
            dest
            for dest in (
                roofline_gate.ROOFLINE_ARG_NAMES | agentx_gate.AGENTX_ARG_NAMES
            )
            if getattr(args, dest) != parser.get_default(dest)
        )
        if rejected:
            flags = ", ".join("--" + dest.replace("_", "-") for dest in rejected)
            selected = f"--mode {args.mode}"
            if args.calibrate:
                selected += " --calibrate"
            parser.error(f"{flags}: not valid with {selected}")

    if not args.results_dir:
        parser.error("--results-dir is required in perf and eval modes")

    tolerance = args.tolerance
    if tolerance is None:
        tolerance = 0.05 if args.mode == "perf" else 0.015

    if args.calibrate:
        if args.mode == "perf":
            baseline = calibrate_perf(args.results_dir, args.gate_ttft_max_concurrency)
        elif args.mode == "eval":
            if args.task_filter == "all":
                task_filter = None
            elif args.task_filter:
                task_filter = set(
                    s.strip() for s in args.task_filter.split(",") if s.strip()
                )
            else:
                task_filter = set(DEFAULT_TASK_FILTER)
            try:
                baseline = calibrate_eval(args.results_dir, task_filter)
            except ValueError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 2
        json.dump(baseline, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0

    if (
        args.baseline is None
        and args.roofline_targets is None
        and args.agentx_gpu_reference is None
    ):
        either = (
            ", --roofline-targets, or --agentx-gpu-reference"
            if args.mode == "perf"
            else ""
        )
        parser.error(f"--baseline{either} is required unless --calibrate is set")
    if len(args.results_dir) != 1:
        parser.error("--results-dir may only be given once in check mode")

    if args.mode == "perf":
        return _run_perf_check(parser, args, tolerance)

    results = load_eval_results(args.results_dir[0])
    if not results:
        print(
            f"ERROR: no results_*.json found under {args.results_dir[0]}",
            file=sys.stderr,
        )
        return 2

    with args.baseline.open() as fh:
        baseline = json.load(fh)
    baseline = baseline_policy.gated_entries(baseline)

    result = check_eval(results, baseline, tolerance)
    if result:
        tol_str = format_drop_range([row.allowed_drop for row in result.failed_rows])
        print(
            f"FAILED: {result.failed_count} task(s) regressed beyond {tol_str}",
            file=sys.stderr,
        )
        return 1
    print("PASS: all evaluated tasks within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
