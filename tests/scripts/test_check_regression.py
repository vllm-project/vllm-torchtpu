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
"""Unit tests for scripts/vllm/benchmarking/check_regression.py."""

import builtins
import importlib.util
import json
import math
import pathlib
import re
import sys

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "check_regression.py"
)
_spec = importlib.util.spec_from_file_location("check_regression", _SCRIPT)
check_regression = importlib.util.module_from_spec(_spec)
# Must be registered before exec_module: the script uses
# `from __future__ import annotations`, so dataclasses resolves its field
# annotations by looking the module up in sys.modules at class-creation time.
sys.modules["check_regression"] = check_regression
_spec.loader.exec_module(check_regression)

if str(_SCRIPT.parent) not in sys.path:
    sys.path.insert(0, str(_SCRIPT.parent))

import agentx_gate  # noqa: E402
import agentx_points  # noqa: E402
import baseline_policy  # noqa: E402
import generate_roofline_targets  # noqa: E402
import roofline_gate  # noqa: E402

_BASELINE_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "baselines"
    / "eval"
)


def test_primary_metric():
    entry = {
        "exact_match,strict_match": 0.885,
        "exact_match_stderr,strict_match": 0.010,
    }
    metric = check_regression.primary_metric(entry)
    assert metric == ("exact_match,strict_match", 0.885)


def test_primary_stderr_matching():
    entry = {
        "exact_match,strict_match": 0.885,
        "exact_match_stderr,strict_match": 0.012,
    }
    stderr = check_regression.primary_stderr(entry)
    assert stderr == 0.012


def test_primary_stderr_custom_extract():
    entry = {
        "exact_match,custom-extract": 0.807,
        "exact_match_stderr,custom-extract": 0.024,
    }
    stderr = check_regression.primary_stderr(entry)
    assert stderr == 0.024


def test_stderr_key():
    assert (
        check_regression.stderr_key("exact_match,strict_match")
        == "exact_match_stderr,strict_match"
    )
    assert check_regression.stderr_key("acc,none") == "acc_stderr,none"
    assert check_regression.stderr_key("exact_match,none") == "exact_match_stderr,none"
    assert check_regression.stderr_key("acc_norm,none") == "acc_norm_stderr,none"
    assert (
        check_regression.stderr_key("pass@1,create_test") == "pass@1_stderr,create_test"
    )
    assert (
        check_regression.stderr_key("pass_at_1,create_test")
        == "pass_at_1_stderr,create_test"
    )
    assert check_regression.stderr_key("pass_at_1,none") == "pass_at_1_stderr,none"
    assert check_regression.stderr_key("acc") == "acc_stderr"
    assert check_regression.stderr_key("acc_stderr,none") == "acc_stderr,none"


def test_primary_stderr_paired_variant():
    entry_em_none = {
        "exact_match,none": 0.85,
        "exact_match_stderr,none": 0.015,
    }
    assert check_regression.primary_stderr(entry_em_none) == 0.015

    entry_acc_norm = {
        "acc_norm,none": 0.72,
        "acc_norm_stderr,none": 0.022,
    }
    assert check_regression.primary_stderr(entry_acc_norm) == 0.022

    # Mismatched metric and stderr should not pair
    entry_mismatch = {
        "exact_match,strict_match": 0.88,
        "acc_stderr,none": 0.03,
    }
    assert check_regression.primary_stderr(entry_mismatch) is None


def test_primary_stderr_absent():
    entry = {
        "exact_match,strict_match": 0.885,
    }
    stderr = check_regression.primary_stderr(entry)
    assert stderr is None


def test_delta_stderr_combines_both_runs():
    metric = "exact_match,strict_match"
    baseline = {metric: 0.88, "exact_match_stderr,strict_match": 0.03}
    results = {metric: 0.86, "exact_match_stderr,strict_match": 0.04}
    # Errors add in quadrature: hypot(0.03, 0.04) == 0.05 exactly.
    assert check_regression.delta_stderr(baseline, results, metric) == 0.05


def test_delta_stderr_assumes_symmetry_when_run_stderr_missing():
    metric = "exact_match,strict_match"
    baseline = {metric: 0.88, "exact_match_stderr,strict_match": 0.03}
    # No stderr on the results side -> assume the run is as noisy as the
    # baseline, recovering sqrt(2) * se.
    got = check_regression.delta_stderr(baseline, {metric: 0.86}, metric)
    assert math.isclose(got, 0.03 * math.sqrt(2))
    # A missing task entry behaves the same way.
    got_none = check_regression.delta_stderr(baseline, None, metric)
    assert math.isclose(got_none, 0.03 * math.sqrt(2))


def test_delta_stderr_uses_run_stderr_when_baseline_missing():
    """A stderr-less baseline still widens the gate, off the run's stderr.

    The baseline is treated as exact, so only the run's side contributes: the
    width is 1x the run's stderr, not the sqrt(2)x a baseline-side stderr
    would give. This is the direction that moves `kimi-k3-tp32-ep.mmlu_pro`,
    whose shipped baseline carries no stderr.
    """
    metric = "exact_match,custom-extract"
    baseline = {metric: 0.88}
    results = {metric: 0.86, "exact_match_stderr,custom-extract": 0.02}
    # hypot(0.0, 0.02) == 0.02: the run's stderr covers its own side only.
    assert math.isclose(check_regression.delta_stderr(baseline, results, metric), 0.02)


def test_delta_stderr_zero_when_neither_side_reports():
    metric = "exact_match,strict_match"
    assert check_regression.delta_stderr({metric: 0.88}, {metric: 0.86}, metric) == 0.0


def test_load_eval_results_ignores_orphan_stderr(tmp_path):
    """A stderr with no matching accuracy value must not create an entry.

    Otherwise the task looks present but metric-less, and a missing-result
    FAIL silently degrades into a SKIP.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    with (results_dir / "results_x.json").open("w") as f:
        json.dump(
            {
                "results": {
                    "orphan": {"exact_match_stderr,strict_match": 0.01},
                    "good": {
                        "exact_match,strict_match": 0.88,
                        "exact_match_stderr,strict_match": 0.01,
                    },
                }
            },
            f,
        )

    loaded = check_regression.load_eval_results(results_dir)
    assert "orphan" not in loaded
    assert loaded["good"] == {
        "exact_match,strict_match": 0.88,
        "exact_match_stderr,strict_match": 0.01,
    }


def test_format_drop_range():
    assert check_regression.format_drop_range([0.015]) == "1.50pp"
    assert check_regression.format_drop_range([0.015, 0.015]) == "1.50pp"
    assert check_regression.format_drop_range([0.015, 0.0526]) == "1.50pp..5.26pp"
    assert (
        check_regression.format_drop_range([0.015, 0.0526], prefix="-")
        == "-1.50pp..-5.26pp"
    )


def test_eval_check_result_truthiness():
    """Truthy only when something failed; `main()` branches on this."""
    passing = check_regression.EvalCheckResult(
        [check_regression.EvalRow("t", "m", "PASS", 0.015)]
    )
    assert not passing
    assert passing.failed_count == 0

    failing = check_regression.EvalCheckResult(
        [check_regression.EvalRow("t", "m", "FAIL", 0.015)]
    )
    assert failing
    assert failing.failed_count == 1

    # An empty check is not a failure.
    assert not check_regression.EvalCheckResult([])


def test_eval_check_result_excludes_ungated_rows_from_range():
    """Rows with no baseline metric must not widen the reported range."""
    result = check_regression.EvalCheckResult(
        [
            check_regression.EvalRow("real", "m", "PASS", 0.05, gated=True),
            check_regression.EvalRow("bogus", "(no acc)", "SKIP", 0.015, gated=False),
        ]
    )
    assert result.allowed_drops == [0.05]


def test_check_eval_pass_exact():
    baseline = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.01,
        }
    }
    results = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
        }
    }
    failed = check_regression.check_eval(results, baseline, tolerance=0.02)
    assert failed.failed_count == 0


def test_check_eval_scales_with_stderr():
    # baseline stderr 0.035, run reports none -> delta stderr is
    # sqrt(2) * 0.035 = 0.0495, allowed drop is 1.645 * 0.0495 = 0.0814.
    baseline = {
        "mmlu_llama_other": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.035,
        }
    }
    # drop of 0.070 -> passes, still inside one-sided 95% noise
    results_pass = {
        "mmlu_llama_other": {
            "exact_match,strict_match": 0.81,
        }
    }
    assert (
        check_regression.check_eval(results_pass, baseline, tolerance=0.02).failed_count
        == 0
    )

    # drop of 0.090 -> fails, beyond 0.0814
    results_fail = {
        "mmlu_llama_other": {
            "exact_match,strict_match": 0.79,
        }
    }
    assert (
        check_regression.check_eval(results_fail, baseline, tolerance=0.02).failed_count
        == 1
    )


def test_check_eval_uses_noisier_run_stderr():
    # The run is much noisier than the baseline (e.g. fewer samples via
    # --limit). The gate must widen to match, not stay pinned to the baseline.
    baseline = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.005,
        }
    }
    noisy_run = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.83,
            "exact_match_stderr,strict_match": 0.050,
        }
    }
    # hypot(0.005, 0.050) = 0.05025, * 1.645 = 0.0827 -> a 0.05 drop passes.
    assert (
        check_regression.check_eval(noisy_run, baseline, tolerance=0.02).failed_count
        == 0
    )

    # Same drop, but a run as precise as the baseline -> hypot is 0.00707,
    # below the floor, so the 0.02 tolerance applies and 0.05 fails.
    quiet_run = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.83,
            "exact_match_stderr,strict_match": 0.005,
        }
    }
    assert (
        check_regression.check_eval(quiet_run, baseline, tolerance=0.02).failed_count
        == 1
    )


def test_check_eval_uses_tolerance_floor_when_stderr_is_smaller():
    # stderr 0.004 on both sides -> 1.645 * hypot = 0.0093, below the 0.02
    # floor, so the flat tolerance governs.
    baseline = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.004,
        }
    }
    results_pass = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.865,
            "exact_match_stderr,strict_match": 0.004,
        }
    }
    # drop of 0.015 -> passes (within 0.02 floor)
    assert (
        check_regression.check_eval(results_pass, baseline, tolerance=0.02).failed_count
        == 0
    )

    results_fail = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.855,
            "exact_match_stderr,strict_match": 0.004,
        }
    }
    # drop of 0.025 -> fails (> 0.02 floor)
    assert (
        check_regression.check_eval(results_fail, baseline, tolerance=0.02).failed_count
        == 1
    )


def test_check_eval_without_stderr():
    # When no stderr is provided, tolerance floor is used strictly
    baseline = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
        }
    }
    results = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.865,
        }
    }
    # delta is -0.015, tolerance is 0.02 -> PASS
    assert (
        check_regression.check_eval(results, baseline, tolerance=0.02).failed_count == 0
    )

    # delta is -0.025, tolerance is 0.02 -> FAIL
    results["mmlu_llama"]["exact_match,strict_match"] = 0.855
    assert (
        check_regression.check_eval(results, baseline, tolerance=0.02).failed_count == 1
    )


def test_check_eval_real_humaneval_shape():
    # The pass_at_1 code benchmarks are the rows the stderr path actually
    # affects: N=164 makes stderr ~2.3pp, far above the 1.5pp default floor.
    baseline = {
        "humaneval_plus_tpu": {
            "pass_at_1,create_test": 0.9085365853658537,
            "pass_at_1_stderr,create_test": 0.022578813351856353,
        }
    }
    # hypot(0.0226, 0.0226) * 1.645 = 0.0525, so a 2.2pp drop is noise.
    results_pass = {
        "humaneval_plus_tpu": {
            "pass_at_1,create_test": 0.8865,
            "pass_at_1_stderr,create_test": 0.022578813351856353,
        }
    }
    assert (
        check_regression.check_eval(
            results_pass, baseline, tolerance=0.015
        ).failed_count
        == 0
    )

    # A 6pp drop is a real regression even at this sample size.
    results_fail = {
        "humaneval_plus_tpu": {
            "pass_at_1,create_test": 0.8485,
            "pass_at_1_stderr,create_test": 0.022578813351856353,
        }
    }
    assert (
        check_regression.check_eval(
            results_fail, baseline, tolerance=0.015
        ).failed_count
        == 1
    )


def test_check_eval_missing_task_fails():
    baseline = {
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.01,
        }
    }
    failed = check_regression.check_eval({}, baseline, tolerance=0.02)
    assert failed.failed_count == 1
    assert failed.failed_rows[0].task == "mmlu_llama"


# Baselines that predate stderr recording. The two mmmu_pro entries report no
# stderr on either side (evalscope task limitation), so they stay on the flat
# tolerance floor; the kimi-k3 entry was hand-written rather than produced by
# --calibrate, so it gets only 1x the run's stderr (hypot(0, se_run)) instead
# of the full sqrt(2) quadrature. Shrink this set, never grow it.
_BASELINES_MISSING_STDERR = {
    "gemma-4-26b-fp8-dp4-tp2-multimodal.mmmu_pro.baseline.json:mmmu_pro",
    "gemma-4-31b-fp8-dp4-tp2-multimodal.mmmu_pro.baseline.json:mmmu_pro",
    "kimi-k3-tp32-ep.mmlu_pro.baseline.json:mmlu_pro",
}


def test_shipped_baselines_are_well_formed():
    """Every checked-in eval baseline must carry an acc key and its stderr.

    Guards against hand-written baselines, which miss the baseline half of the
    quadrature (or all of it, for tasks whose runner emits no stderr either).
    """
    files = sorted(_BASELINE_DIR.glob("*.baseline.json"))
    assert files, f"no baselines found under {_BASELINE_DIR}"
    missing = set()
    for path in files:
        with path.open() as fh:
            baseline = json.load(fh)
        for task, metrics in baseline.items():
            if task.startswith("_"):
                continue  # metadata block, filtered by main()
            metric = check_regression.primary_metric(metrics)
            assert metric is not None, f"{path.name}:{task} has no known acc key"
            if check_regression.primary_stderr(metrics, metric.name) is None:
                missing.add(f"{path.name}:{task}")

    new_gaps = missing - _BASELINES_MISSING_STDERR
    assert not new_gaps, (
        "new baseline(s) missing stderr, regenerate with --calibrate: "
        + ", ".join(sorted(new_gaps))
    )

    fixed = _BASELINES_MISSING_STDERR - missing
    assert not fixed, (
        "these baselines now have stderr; drop them from "
        "_BASELINES_MISSING_STDERR: " + ", ".join(sorted(fixed))
    )


def test_check_regression_cli(tmp_path, monkeypatch):
    baseline_file = tmp_path / "test.baseline.json"
    baseline_data = {
        "_source": {
            "description": "metadata block, must not be gated as a task",
            "url": "https://example.invalid/run",
        },
        "mmlu_llama": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.01,
        },
        "mmlu_llama_other": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.035,
        },
    }
    with baseline_file.open("w") as f:
        json.dump(baseline_data, f)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    results_file = results_dir / "results_mmlu_llama.json"
    # mmlu_llama: drop 0.01, allowed 1.645 * hypot(0.01, 0.01) = 0.0233
    # mmlu_llama_other: drop 0.03, allowed 1.645 * hypot(0.035, 0.035) = 0.0814
    results_data = {
        "results": {
            "mmlu_llama": {
                "exact_match,strict_match": 0.87,
                "exact_match_stderr,strict_match": 0.01,
            },
            "mmlu_llama_other": {
                "exact_match,strict_match": 0.85,
                "exact_match_stderr,strict_match": 0.035,
            },
        }
    }
    with results_file.open("w") as f:
        json.dump(results_data, f)

    # CLI test passing with default tolerance (0.015)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--mode",
            "eval",
            "--results-dir",
            str(results_dir),
            "--baseline",
            str(baseline_file),
        ],
    )
    ret = check_regression.main()
    assert ret == 0

    # CLI test failing when other drops beyond its combined stderr (0.0814)
    results_data["results"]["mmlu_llama_other"]["exact_match,strict_match"] = 0.79
    with results_file.open("w") as f:
        json.dump(results_data, f)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--mode",
            "eval",
            "--results-dir",
            str(results_dir),
            "--baseline",
            str(baseline_file),
        ],
    )
    ret = check_regression.main()
    assert ret == 1


def test_check_regression_cli_output(tmp_path, monkeypatch, capsys):
    baseline_file = tmp_path / "test.baseline.json"
    baseline_data = {
        "mmlu_llama_other": {
            "exact_match,strict_match": 0.88,
            "exact_match_stderr,strict_match": 0.035,
        }
    }
    with baseline_file.open("w") as f:
        json.dump(baseline_data, f)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    results_file = results_dir / "results_mmlu_llama.json"
    results_data = {
        "results": {
            "mmlu_llama_other": {
                "exact_match,strict_match": 0.79,
                "exact_match_stderr,strict_match": 0.035,
            }
        }
    }
    with results_file.open("w") as f:
        json.dump(results_data, f)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--mode",
            "eval",
            "--results-dir",
            str(results_dir),
            "--baseline",
            str(baseline_file),
        ],
    )
    ret = check_regression.main()
    assert ret == 1
    captured = capsys.readouterr()
    assert (
        "| task | metric | actual | baseline | stderr(diff) |"
        " allowed drop | delta | status |" in captured.out
    )
    assert "FAILED: 1 task(s) regressed beyond 8.14pp" in captured.err


def test_check_eval_missing_primary_metric_fails_as_no_result():
    # The results carry acc,none only. It must not stand in for the baseline's
    # exact_match,strict_match, which it would pass against (0.95 vs. 0.90).
    baseline = {"mmlu_llama": {"exact_match,strict_match": 0.90, "acc,none": 0.90}}
    results = {"mmlu_llama": {"acc,none": 0.95}}
    row = check_regression.check_eval(results, baseline, 0.015).rows[0]
    assert (row.metric, row.status) == ("(no result)", "FAIL")


def test_check_eval_compares_the_baseline_metric_by_name():
    # exact_match,strict_match comes first in ACC_KEYS, but the baseline gates
    # acc,none: the drop is 0.90 - 0.80, not 0.90 - 0.95.
    baseline = {"mmlu_llama": {"acc,none": 0.90}}
    results = {"mmlu_llama": {"exact_match,strict_match": 0.95, "acc,none": 0.80}}
    row = check_regression.check_eval(results, baseline, 0.015).rows[0]
    assert (row.metric, row.actual, row.status) == ("acc,none", 0.80, "FAIL")


def _write_eval_run(run_dir, results):
    run_dir.mkdir()
    (run_dir / "results_x.json").write_text(json.dumps({"results": results}))
    return run_dir


def _run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["check_regression.py", *argv])
    return check_regression.main()


# How the error for a run with no selected task ends.
_TASK_FILTER_HINT = (
    "--task-filter takes comma-separated tasks or 'all' and defaults to "
    "mmlu_llama, mmlu_llama_humanities, mmlu_llama_stem, "
    "mmlu_llama_social_sciences, mmlu_llama_other, mmlu_pro, "
    "humaneval_plus_tpu, mbpp_plus_tpu"
)


def test_calibrate_eval_rejects_bad_runs(tmp_path, monkeypatch, capsys):
    good = _write_eval_run(tmp_path / "good", {"mmlu_pro": {"acc,none": 0.5}})
    other = _write_eval_run(tmp_path / "other", {"mbpp": {"acc,none": 0.5}})
    both = _write_eval_run(
        tmp_path / "both", {"mmlu_pro": {"acc,none": 0.5}, "mbpp": {"acc,none": 0.5}}
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(ValueError, match="no selected eval results under .*empty"):
        check_regression.calibrate_eval([good, empty], None)
    # The task filter removes the only task of the second run.
    with pytest.raises(ValueError, match="no selected eval results under .*other"):
        check_regression.calibrate_eval([good, other], {"mmlu_pro"})
    with pytest.raises(ValueError, match="not in every run: mbpp acc,none"):
        check_regression.calibrate_eval([good, both], None)

    argv = ["--mode", "eval", "--calibrate", "--task-filter", "all"]
    for bad, error in (
        (
            empty,
            f"ERROR: no selected eval results under {empty} (tasks found: none); "
            f"{_TASK_FILTER_HINT}\n",
        ),
        (both, "ERROR: not in every run: mbpp acc,none\n"),
    ):
        ret = _run_cli(
            monkeypatch, *argv, "--results-dir", str(good), "--results-dir", str(bad)
        )
        assert ret == 2
        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", error)


def test_cli_calibrate_eval_names_task_filter_when_no_task_is_selected(
    tmp_path, monkeypatch, capsys
):
    # Without --task-filter the default list selects mmlu_pro in the first run
    # and leaves out mmmu_pro, the only task of the second.
    good = _write_eval_run(tmp_path / "good", {"mmlu_pro": {"acc,none": 0.5}})
    mmmu = _write_eval_run(tmp_path / "mmmu", {"mmmu_pro": {"acc,none": 0.5}})
    argv = ["--mode", "eval", "--calibrate"]
    ret = _run_cli(
        monkeypatch, *argv, "--results-dir", str(good), "--results-dir", str(mmmu)
    )
    assert ret == 2
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (
        "",
        f"ERROR: no selected eval results under {mmmu} (tasks found: mmmu_pro); "
        f"{_TASK_FILTER_HINT}\n",
    )


@pytest.mark.parametrize(
    ("run_results", "expected_baseline"),
    [
        # `extra` is in the first run only; the task filter removes it before
        # the runs are compared, so it does not count as a metric lost by a
        # run. The asymmetric values separate the median (0.5) from the mean
        # (0.6).
        pytest.param(
            (
                {"mmlu_pro": {"acc,none": 0.5}, "extra": {"acc,none": 0.1}},
                {"mmlu_pro": {"acc,none": 0.5}},
                {"mmlu_pro": {"acc,none": 0.8}},
            ),
            {"mmlu_pro": {"acc,none": 0.5}},
            id="filtered_task_in_one_run",
        ),
        # The second run lacks only the stderr. It still calibrates, and the
        # baseline takes the median of the stderrs the other two reported.
        pytest.param(
            (
                {"mmlu_pro": {"acc,none": 0.5, "acc_stderr,none": 0.02}},
                {"mmlu_pro": {"acc,none": 0.6}},
                {"mmlu_pro": {"acc,none": 0.9, "acc_stderr,none": 0.04}},
            ),
            {"mmlu_pro": {"acc,none": 0.6, "acc_stderr,none": 0.03}},
            id="stderr_missing_from_one_run",
        ),
    ],
)
def test_cli_calibrate_eval_writes_median_of_selected_tasks(
    tmp_path, monkeypatch, capsys, run_results, expected_baseline
):
    runs = [
        _write_eval_run(tmp_path / f"run{i}", results)
        for i, results in enumerate(run_results)
    ]
    argv = ["--mode", "eval", "--calibrate", "--task-filter", "mmlu_pro"]
    for run in runs:
        argv += ["--results-dir", str(run)]
    assert _run_cli(monkeypatch, *argv) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == expected_baseline
    assert captured.err == ""


# --- Freeze policy: a frozen baseline changes only with owner approval ---

_TASK = {"mmlu_pro": {"acc,none": 0.90}}
_RAISED = {"mmlu_pro": {"acc,none": 0.93}}
_FROZEN = {"state": "frozen", "owner": "alice"}
_APPROVAL_1 = {"approver": "alice", "reference": "https://example.invalid/pull/1"}
_APPROVAL_2 = {"approver": "alice", "reference": "https://example.invalid/pull/2"}
_NO_APPROVAL = (
    "frozen baseline changed without a new _policy.approval record from owner 'alice'"
)
_FROZEN_DELETED = (
    "frozen baseline cannot be deleted; unfreeze it with a new _policy.approval "
    "record from owner 'alice' first"
)
_WRONG_APPROVER = (
    "frozen baseline changed with approval from 'bob', but its owner is 'alice'"
)


@pytest.mark.parametrize("baseline", [_TASK, {"_policy": {}}])
def test_parse_policy_defaults_to_development(baseline):
    assert baseline_policy.parse_policy(baseline) == baseline_policy.BaselinePolicy(
        state="development", owner=None, approval=None
    )


def test_parse_policy_frozen_with_approval():
    policy = baseline_policy.parse_policy(
        {
            "_policy": {
                "state": " frozen ",
                "owner": " @Alice ",
                "approval": {
                    "approver": " @ALICE ",
                    "reference": " https://example.invalid/pull/1 ",
                },
            }
        }
    )
    assert policy == baseline_policy.BaselinePolicy(
        state="frozen",
        owner="alice",
        approval=baseline_policy.BaselineApproval(
            "alice", "https://example.invalid/pull/1"
        ),
    )


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (None, "_policy must be an object"),
        ("frozen", "_policy must be an object"),
        (
            {"status": "frozen", "owner": "alice"},
            r"unknown _policy field\(s\): 'status'",
        ),
        ({"state": "golden"}, "_policy.state must be 'development' or 'frozen'"),
        ({"state": "frozen"}, "_policy.owner must be a non-empty string"),
        ({"state": "frozen", "owner": " "}, "_policy.owner must be a non-empty"),
        ({"state": "frozen", "owner": "@"}, "_policy.owner must be a non-empty"),
        ({"state": "frozen", "owner": " @@@ "}, "_policy.owner must be a non-empty"),
        (
            {"state": "frozen", "owner": "@ alice"},
            "_policy.owner must be a non-empty string without whitespace",
        ),
        (
            {"state": "frozen", "owner": "alice bob"},
            "_policy.owner must be a non-empty string without whitespace",
        ),
        # A development block need not name an owner, but may not name a bad one.
        ({"owner": ""}, "_policy.owner must be a non-empty string"),
        ({"approval": "alice"}, "_policy.approval must be an object"),
        (
            {"approval": {"approver": "@", "reference": "https://example.invalid/1"}},
            "_policy.approval.approver must be a non-empty string",
        ),
        (
            {
                "approval": {
                    "approver": "@ alice",
                    "reference": "https://example.invalid/1",
                }
            },
            "_policy.approval.approver must be a non-empty string without whitespace",
        ),
        (
            {"approval": {"approver": "alice"}},
            "_policy.approval.reference must be a non-empty string",
        ),
        (
            {
                "approval": {
                    "approver": "alice",
                    "reference": "https://example.invalid/pull/1",
                    "extra": "nope",
                }
            },
            r"unknown _policy\.approval field\(s\): 'extra'",
        ),
    ],
)
def test_parse_policy_rejects_malformed_block(policy, message):
    with pytest.raises(ValueError, match=message):
        baseline_policy.parse_policy({"_policy": policy})
    with pytest.raises(ValueError, match=f"^--baseline: .*{message}"):
        baseline_policy.parse_policy({"_policy": policy}, label="--baseline")


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        # New file, and development baselines, change freely.
        (None, _RAISED, None),
        (_TASK, _RAISED, None),
        ({**_TASK, "_policy": {"state": "development"}}, _RAISED, None),
        # Deleting an unfrozen baseline needs no approval; deleting a frozen
        # baseline is rejected.
        (_TASK, None, None),
        ({**_TASK, "_policy": {"state": "development"}}, None, None),
        ({**_TASK, "_policy": _FROZEN}, None, _FROZEN_DELETED),
        # Freezing a development baseline needs no approval.
        (_TASK, {**_RAISED, "_policy": _FROZEN}, None),
        # A frozen baseline may change informational metadata (_source), but not
        # gated values or _meta.
        (
            {**_TASK, "_policy": _FROZEN},
            {
                **_TASK,
                "_policy": _FROZEN,
                "_source": {"url": "https://example.invalid"},
            },
            None,
        ),
        (
            {
                **_TASK,
                "_policy": _FROZEN,
                "_meta": {"schema_version": 1, "params": {"limit": 100}},
            },
            {
                **_TASK,
                "_policy": _FROZEN,
                "_meta": {"schema_version": 1, "params": {"limit": 50}},
            },
            _NO_APPROVAL,
        ),
        (
            {**_TASK, "_policy": _FROZEN},
            {
                **_TASK,
                "_policy": _FROZEN,
                "_meta": {"schema_version": 1, "params": {"limit": 100}},
            },
            _NO_APPROVAL,
        ),
        (
            {
                **_TASK,
                "_policy": _FROZEN,
                "_meta": {"schema_version": 1, "params": {"limit": 100}},
            },
            {**_TASK, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {
                **_TASK,
                "_policy": _FROZEN,
                "_meta": {"schema_version": 1, "params": {"limit": 100}},
            },
            {
                **_TASK,
                "_policy": {**_FROZEN, "approval": _APPROVAL_1},
                "_meta": {"schema_version": 1, "params": {"limit": 50}},
            },
            None,
        ),
        ({**_TASK, "_policy": _FROZEN}, {**_RAISED, "_policy": _FROZEN}, _NO_APPROVAL),
        # Dropping the policy block or the task does not unfreeze it.
        ({**_TASK, "_policy": _FROZEN}, _TASK, _NO_APPROVAL),
        ({**_TASK, "_policy": _FROZEN}, {"_policy": _FROZEN}, _NO_APPROVAL),
        # Adding a gated key (such as a stderr that widens the eval gate) is
        # also a gated-value change.
        (
            {**_TASK, "_policy": _FROZEN},
            {
                "mmlu_pro": {"acc,none": 0.90, "acc_stderr,none": 0.05},
                "_policy": _FROZEN,
            },
            _NO_APPROVAL,
        ),
        # GitHub handle normalization: @Alice and alice match case-insensitively.
        (
            {**_TASK, "_policy": _FROZEN},
            {
                **_RAISED,
                "_policy": {
                    **_FROZEN,
                    "approval": {
                        "approver": "@Alice",
                        "reference": "https://example.invalid/pull/1",
                    },
                },
            },
            None,
        ),
        (
            {**_TASK, "_policy": {"state": "frozen", "owner": "@Alice"}},
            {**_RAISED, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            None,
        ),
        # Unfreezing is a change, also when the owner stays.
        (
            {**_TASK, "_policy": _FROZEN},
            {**_TASK, "_policy": {"state": "development", "owner": "alice"}},
            _NO_APPROVAL,
        ),
        # Handing the file to another owner is a change too.
        (
            {**_TASK, "_policy": _FROZEN},
            {**_TASK, "_policy": {"state": "frozen", "owner": "bob"}},
            _NO_APPROVAL,
        ),
        # An approval that was already in the old file does not count again,
        # even with extra whitespace, leading '@', or different casing.
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {**_RAISED, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            _NO_APPROVAL,
        ),
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {
                **_RAISED,
                "_policy": {
                    **_FROZEN,
                    "approval": {
                        "approver": " @Alice ",
                        "reference": "https://example.invalid/pull/1 ",
                    },
                },
            },
            _NO_APPROVAL,
        ),
        # Stripping or mutating an existing approval without a new owner
        # approval is rejected (blocks two-step strip-then-replay).
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {**_TASK, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {
                **_TASK,
                "_policy": {
                    **_FROZEN,
                    "approval": {
                        "approver": "bob",
                        "reference": "https://example.invalid/pull/3",
                    },
                },
            },
            _WRONG_APPROVER,
        ),
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_2}},
            None,
        ),
        # Type-aware gated value equality covers bools, int vs float, and lists.
        (
            {"task": {"flag": True}, "_policy": _FROZEN},
            {"task": {"flag": True}, "_policy": _FROZEN},
            None,
        ),
        (
            {"task": {"flag": True}, "_policy": _FROZEN},
            {"task": {"flag": False}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {"task": {"acc,none": 1}, "_policy": _FROZEN},
            {"task": {"acc,none": 1.0}, "_policy": _FROZEN},
            None,
        ),
        (
            {"task": {"acc,none": 1}, "_policy": _FROZEN},
            {"task": {"acc,none": 1.5}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {"task": {"vals": [1, 2.0, True]}, "_policy": _FROZEN},
            {"task": {"vals": [1.0, 2, True]}, "_policy": _FROZEN},
            None,
        ),
        (
            {"task": {"vals": [1, 2]}, "_policy": _FROZEN},
            {"task": {"vals": [1]}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {"task": {"vals": [1]}, "_policy": _FROZEN},
            {"task": {"vals": [True]}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {"task": {"acc,none": 1}, "_policy": _FROZEN},
            {"task": {"acc,none": True}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {"task": {"acc,none": 0}, "_policy": _FROZEN},
            {"task": {"acc,none": False}, "_policy": _FROZEN},
            _NO_APPROVAL,
        ),
        (
            {**_TASK, "_policy": {**_FROZEN, "approval": _APPROVAL_1}},
            {**_RAISED, "_policy": {**_FROZEN, "approval": _APPROVAL_2}},
            None,
        ),
        (
            {**_TASK, "_policy": _FROZEN},
            {
                **_RAISED,
                "_policy": {
                    "state": "frozen",
                    "owner": "bob",
                    "approval": {
                        "approver": "bob",
                        "reference": "https://example.invalid/3",
                    },
                },
            },
            _WRONG_APPROVER,
        ),
    ],
)
def test_check_baseline_update(old, new, expected):
    assert baseline_policy.check_baseline_update(old, new) == expected


def test_check_baseline_update_requires_at_least_one_baseline():
    with pytest.raises(ValueError, match="at least one of old or new baseline"):
        baseline_policy.check_baseline_update(None, None)


def test_format_update_result():
    path = pathlib.Path("baseline.json")
    assert (
        baseline_policy.format_update_result(path, None)
        == "PASS: baseline update follows its freeze policy."
    )
    assert (
        baseline_policy.format_update_result(path, _NO_APPROVAL)
        == f"FAILED: {path}: {_NO_APPROVAL}"
    )


def test_cli_update_mode(tmp_path, monkeypatch, capsys):
    old_file = tmp_path / "old.json"
    new_file = tmp_path / "new.json"
    old_file.write_text(json.dumps({**_TASK, "_policy": _FROZEN}))
    new_only = ["--mode", "update", "--baseline", str(new_file)]
    with_previous = [*new_only, "--previous-baseline", str(old_file)]
    passed = (0, "PASS: baseline update follows its freeze policy.\n", "")
    new_no_owner = (
        2,
        "",
        f"ERROR: --baseline {new_file}: _policy.owner must be a non-empty string\n",
    )

    def run(new_policy, argv):
        new_file.write_text(json.dumps({**_RAISED, "_policy": new_policy}))
        ret = _run_cli(monkeypatch, *argv)
        captured = capsys.readouterr()
        return ret, captured.out, captured.err

    violation = (1, "", f"FAILED: {new_file}: {_NO_APPROVAL}\n")
    assert run(_FROZEN, with_previous) == violation
    # Without a previous file the same content is a new baseline.
    assert run(_FROZEN, new_only) == passed
    assert run({**_FROZEN, "approval": _APPROVAL_1}, with_previous) == passed
    # Approver handle is normalized (leading '@' and case are ignored).
    assert (
        run(
            {
                **_FROZEN,
                "approval": {
                    "approver": "@Alice",
                    "reference": "https://example.invalid/pull/1",
                },
            },
            with_previous,
        )
        == passed
    )
    # A malformed block exits 2 and attributes the error to --baseline or
    # --previous-baseline.
    assert run({"state": "frozen"}, with_previous) == new_no_owner
    assert run({"state": "frozen"}, new_only) == new_no_owner

    bad_old = tmp_path / "bad_old.json"
    bad_old.write_text(json.dumps({**_TASK, "_policy": {"state": "frozen"}}))
    assert run(_FROZEN, [*new_only, "--previous-baseline", str(bad_old)]) == (
        2,
        "",
        f"ERROR: --previous-baseline {bad_old}: _policy.owner must be a non-empty"
        " string\n",
    )

    # Deleting a baseline (--previous-baseline without --baseline): frozen fails,
    # development and no-policy pass, malformed previous exits 2.
    ret = _run_cli(
        monkeypatch, "--mode", "update", "--previous-baseline", str(old_file)
    )
    captured = capsys.readouterr()
    assert (ret, captured.out, captured.err) == (
        1,
        "",
        f"FAILED: {old_file}: {_FROZEN_DELETED}\n",
    )

    dev_old = tmp_path / "dev_old.json"
    for dev_payload in (_TASK, {**_TASK, "_policy": {"state": "development"}}):
        dev_old.write_text(json.dumps(dev_payload))
        ret = _run_cli(
            monkeypatch, "--mode", "update", "--previous-baseline", str(dev_old)
        )
        captured = capsys.readouterr()
        assert (ret, captured.out, captured.err) == passed

    ret = _run_cli(monkeypatch, "--mode", "update", "--previous-baseline", str(bad_old))
    captured = capsys.readouterr()
    assert (ret, captured.out, captured.err) == (
        2,
        "",
        f"ERROR: --previous-baseline {bad_old}: _policy.owner must be a non-empty"
        " string\n",
    )

    # Recalibrating with --calibrate drops _policy; update mode rejects replacing
    # a frozen baseline with that output.
    eval_run = _write_eval_run(tmp_path / "eval_run", _RAISED)
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "eval",
            "--calibrate",
            "--task-filter",
            "mmlu_pro",
            "--results-dir",
            str(eval_run),
        )  # fmt: skip
        == 0
    )
    calibrated = capsys.readouterr().out
    assert "_policy" not in json.loads(calibrated)
    cal_file = tmp_path / "calibrated.json"
    cal_file.write_text(calibrated)
    ret = _run_cli(
        monkeypatch,
        "--mode", "update",
        "--previous-baseline", str(old_file),
        "--baseline", str(cal_file),
    )  # fmt: skip
    captured = capsys.readouterr()
    assert (ret, captured.out, captured.err) == (
        1,
        "",
        f"FAILED: {cal_file}: {_NO_APPROVAL}\n",
    )


# What each mode needs after the flags that select it; BASELINE and RESULTS
# stand for real paths.
_UPDATE = "--mode update"
_MODE_ARGS = {
    _UPDATE: ["--baseline", "BASELINE"],
    "--mode perf": ["--results-dir", "RESULTS", "--baseline", "BASELINE"],
    "--mode eval": ["--results-dir", "RESULTS", "--baseline", "BASELINE"],
    "--mode perf --calibrate": ["--results-dir", "RESULTS"],
    "--mode eval --calibrate": ["--results-dir", "RESULTS"],
}
_RESULT_MODES = [mode for mode in _MODE_ARGS if mode != _UPDATE]
_NOT_PERF_CHECK = [mode for mode in _MODE_ARGS if mode != "--mode perf"]
_ROOFLINE_FLAGS = [
    ["--roofline-targets", "targets.json"],
    ["--config-name", "some-config"],
    ["--chips", "4"],
    ["--min-roofline-ratio", "0.8"],
    ["--enforce-unverified-rooflines"],
    ["--agentx-gpu-reference", "gpu.json"],
    ["--min-gpu-ratio", "0.8"],
]


def _assert_usage_error(monkeypatch, capsys, argv, error):
    """The command line exits 2 with `error` as its only message."""
    with pytest.raises(SystemExit) as exc_info:
        _run_cli(monkeypatch, *argv)
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(f"check_regression.py: error: {error}\n")


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (
            ["--mode", "update"],
            "--baseline or --previous-baseline is required in update mode",
        ),
        (
            ["--mode", "perf", "--baseline", "b.json"],
            "--results-dir is required in perf and eval modes",
        ),
        # Without the check this run would write an empty baseline and exit 0.
        (
            ["--mode", "eval", "--calibrate"],
            "--results-dir is required in perf and eval modes",
        ),
        (
            ["--mode", "eval", "--results-dir", "r"],
            "--baseline is required unless --calibrate is set",
        ),
        (
            ["--mode", "perf", "--results-dir", "r"],
            "--baseline, --roofline-targets, or --agentx-gpu-reference is "
            "required unless --calibrate is set",
        ),
        (
            ["--mode", "perf", "--results-dir", "r", "--roofline-targets", "t.json"],
            "--config-name is required with --roofline-targets",
        ),
        (
            [
                "--mode",
                "perf",
                "--results-dir",
                "r",
                "--baseline",
                "b.json",
                "--min-roofline-ratio",
                "0.8",
            ],
            "--min-roofline-ratio requires --roofline-targets",
        ),
        (
            [
                "--mode",
                "perf",
                "--results-dir",
                "r",
                "--agentx-gpu-reference",
                "gpu.json",
                "--chips",
                "8",
                "--min-roofline-ratio",
                "0.8",
            ],
            "--min-roofline-ratio requires --roofline-targets",
        ),
        (
            [
                "--mode",
                "perf",
                "--results-dir",
                "r",
                "--roofline-targets",
                "t.json",
                "--config-name",
                "cfg",
                "--enforce-unverified-rooflines",
            ],
            "--enforce-unverified-rooflines requires --min-roofline-ratio",
        ),
        (
            [
                "--mode",
                "perf",
                "--results-dir",
                "r",
                "--baseline",
                "b.json",
                "--min-gpu-ratio",
                "0.8",
            ],
            "--min-gpu-ratio requires --agentx-gpu-reference",
        ),
        (
            [
                "--mode",
                "perf",
                "--results-dir",
                "r",
                "--roofline-targets",
                "t.json",
                "--config-name",
                "cfg",
                "--min-gpu-ratio",
                "0.8",
            ],
            "--min-gpu-ratio requires --agentx-gpu-reference",
        ),
        *[
            (
                ["--mode", "perf", "--results-dir", "r", "--baseline", "b.json", *flag],
                f"{flag[0]} requires --roofline-targets or --agentx-gpu-reference",
            )
            for flag in _ROOFLINE_FLAGS[1:3]
        ],
    ],
)
def test_cli_requires_the_flags_a_mode_reads(monkeypatch, capsys, argv, error):
    _assert_usage_error(monkeypatch, capsys, argv, error)


# (mode, flags it does not take, the flags the error names)
_NOT_VALID_CASES = [
    (_UPDATE, ["--calibrate"], "--calibrate"),
    (_UPDATE, ["--tolerance", "0.1"], "--tolerance"),
    (_UPDATE, ["--results-dir", "RESULTS"], "--results-dir"),
    (_UPDATE, ["--task-filter", "mmlu_pro"], "--task-filter"),
    # 0 is a real value of this flag, not "flag not given".
    (_UPDATE, ["--gate-ttft-max-concurrency", "0"], "--gate-ttft-max-concurrency"),
    (_UPDATE, ["--tolerance", "0.1", "--calibrate"], "--calibrate, --tolerance"),
    *[
        (mode, ["--previous-baseline", "BASELINE"], "--previous-baseline")
        for mode in _RESULT_MODES
    ],
    *[(mode, flag, flag[0]) for flag in _ROOFLINE_FLAGS for mode in _NOT_PERF_CHECK],
]


@pytest.mark.parametrize(
    ("mode", "flags", "named"),
    _NOT_VALID_CASES,
    ids=[f"{mode} {' '.join(flags)}" for mode, flags, _ in _NOT_VALID_CASES],
)
def test_cli_rejects_flags_the_mode_does_not_take(
    tmp_path, monkeypatch, capsys, mode, flags, named
):
    """A flag given to a mode that does not take it is a usage error."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_TASK))
    results = _write_eval_run(tmp_path / "results", _TASK)
    paths = {"BASELINE": str(baseline), "RESULTS": str(results)}
    argv = [paths.get(arg, arg) for arg in mode.split() + _MODE_ARGS[mode] + flags]
    _assert_usage_error(monkeypatch, capsys, argv, f"{named}: not valid with {mode}")


def test_cli_help_renders(monkeypatch, capsys):
    """argparse %-formats each help string, so a bare % in one breaks --help."""
    monkeypatch.setenv("COLUMNS", "1000")
    with pytest.raises(SystemExit) as exc_info:
        _run_cli(monkeypatch, "--help")
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--roofline-targets ROOFLINE_TARGETS" in out
    assert "--min-roofline-ratio MIN_ROOFLINE_RATIO" in out
    assert "--agentx-gpu-reference AGENTX_GPU_REFERENCE" in out
    assert "--min-gpu-ratio MIN_GPU_RATIO" in out
    options_section = out.split("options:\n", 1)[1]
    roofline_help = options_section.split("--roofline-targets ", 1)[1].split(
        "--config-name ", 1
    )[0]
    config_help = options_section.split("--config-name ", 1)[1].split("--chips ", 1)[0]
    chips_help = options_section.split("--chips ", 1)[1].split(
        "--min-roofline-ratio ", 1
    )[0]
    assert "--min-roofline-ratio" in roofline_help
    assert "--agentx-gpu-reference" in config_help
    assert "--agentx-gpu-reference" in chips_help


def test_cli_accepts_existing_perf_eval_and_calibrate_flags(
    tmp_path, monkeypatch, capsys
):
    """Existing perf, eval, and calibrate CLI flags remain accepted."""
    perf_dir = tmp_path / "perf_results"
    perf_dir.mkdir()
    (perf_dir / "isl1024_osl1024_c1.json").write_text(
        json.dumps(
            {
                "completed": 64,
                "num_prompts": 64,
                "median_ttft_ms": 100.0,
                "median_tpot_ms": 20.0,
                "total_token_throughput": 1000.0,
                "output_throughput": 500.0,
            }
        )
    )
    perf_baseline = tmp_path / "perf.baseline.json"
    perf_baseline.write_text(
        json.dumps(
            {
                "isl1024_osl1024_c1": {
                    "completed": 64,
                    "median_tpot_ms": 20.0,
                    "total_token_throughput": 1000.0,
                    "output_token_throughput": 500.0,
                }
            }
        )
    )
    eval_dir = _write_eval_run(tmp_path / "eval_results", _TASK)
    eval_baseline = tmp_path / "eval.baseline.json"
    eval_baseline.write_text(json.dumps(_TASK))

    ret = _run_cli(
        monkeypatch,
        "--mode", "perf", "--results-dir", str(perf_dir),
        "--baseline", str(perf_baseline), "--tolerance", "0.1",
    )  # fmt: skip
    assert ret == 0
    assert "PASS: all gated metrics within tolerance." in capsys.readouterr().out

    ret = _run_cli(
        monkeypatch,
        "--mode", "eval", "--results-dir", str(eval_dir),
        "--baseline", str(eval_baseline), "--tolerance", "0.1",
    )  # fmt: skip
    assert ret == 0
    assert "PASS: all evaluated tasks within tolerance." in capsys.readouterr().out

    ret = _run_cli(
        monkeypatch,
        "--mode", "perf", "--calibrate", "--results-dir", str(perf_dir),
        "--gate-ttft-max-concurrency", "0",
    )  # fmt: skip
    assert ret == 0
    cal_perf = json.loads(capsys.readouterr().out)
    assert "median_ttft_ms" not in cal_perf["isl1024_osl1024_c1"]

    ret = _run_cli(
        monkeypatch,
        "--mode", "eval", "--calibrate", "--results-dir", str(eval_dir),
        "--task-filter", "all",
    )  # fmt: skip
    assert ret == 0
    assert json.loads(capsys.readouterr().out) == _TASK


@pytest.mark.parametrize(
    ("content", "error"),
    [
        # A missing file, invalid JSON, and NaN/Infinity: reason follows label + path.
        (None, "ERROR: cannot read {label} {bad}: "),
        ("{not json", "ERROR: cannot read {label} {bad}: "),
        ('{"mmlu_pro": {"acc,none": NaN}}', "ERROR: cannot read {label} {bad}: "),
        ('{"mmlu_pro": {"acc,none": Infinity}}', "ERROR: cannot read {label} {bad}: "),
        ("[]", "ERROR: {label} {bad} must hold a JSON object\n"),
    ],
)
def test_cli_update_mode_unreadable_file_exits_2(
    tmp_path, monkeypatch, capsys, content, error
):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_TASK))
    bad = tmp_path / "bad.json"
    if content is not None:
        bad.write_text(content)
    for baseline, previous, label in (
        (bad, good, "--baseline"),
        (good, bad, "--previous-baseline"),
    ):
        ret = _run_cli(
            monkeypatch,
            "--mode", "update", "--baseline", str(baseline),
            "--previous-baseline", str(previous),
        )  # fmt: skip
        assert ret == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith(error.format(label=label, bad=bad))
        assert captured.err.count("\n") == 1


def test_shipped_baselines_load_as_strict_json():
    """Every shipped baseline loads as NaN-free JSON and parses its `_policy`.

    No shipped baseline carries a `_policy` block yet, so today this checks
    strict loading; the policy schema is covered by the parse_policy tests.
    """
    files = sorted(_BASELINE_DIR.parent.rglob("*.baseline.json"))
    assert files, f"no baselines found under {_BASELINE_DIR.parent}"
    for path in files:
        baseline_policy.parse_policy(baseline_policy.load_json_object(path))


# --- Advisory roofline reporting ---

_ROOFLINE_TARGETS_PATH = _BASELINE_DIR.parent / "perf" / "v7x" / "roofline_targets.json"
_ROOFLINE_METRIC = "output_token_throughput_per_chip"
_ROOFLINE_TABLE = (
    "| key | metric | actual/chip | roofline/chip | % of roofline | status |\n"
    "|---|---|---:|---:|---:|---|\n"
)
_ROOFLINE_PASS = "PASS: advisory speed checks complete.\n"
# One config with a cell of each status, one without a chip count, and one
# that is not modeled.
_TARGETS = {
    "targets": {
        "cfg": {
            "num_chips": 4,
            "cells": {
                "isl1024_osl1024_c1": {_ROOFLINE_METRIC: 1000.0, "status": "ok"},
                "isl1024_osl1024_c2": {_ROOFLINE_METRIC: 200.0, "status": "unverified"},
                "isl1024_osl1024_c4": {"status": "oom"},
                "isl1024_osl1024_c8": {_ROOFLINE_METRIC: 500.0},
            },
        },
        "cfg-no-chips": {"cells": {"isl1024_osl1024_c1": {_ROOFLINE_METRIC: 1000.0}}},
    },
    "not_modeled": {"cfg-1p1d": {"reason": "disaggregated", "detail": "No model."}},
}


def _write_perf_cell(results_dir, cell_key, **metrics):
    results_dir.mkdir(exist_ok=True)
    payload = {"completed": 64, "num_prompts": 64, **metrics}
    (results_dir / f"{cell_key}.json").write_text(json.dumps(payload))


@pytest.fixture
def roofline_run(tmp_path, monkeypatch, capsys):
    """Run perf check mode on `_TARGETS`; return (exit code, stdout, stderr)."""
    targets_file = tmp_path / "targets.json"
    targets_file.write_text(json.dumps(_TARGETS))
    results_dir = tmp_path / "results"
    _write_perf_cell(results_dir, "isl1024_osl1024_c1", output_throughput=3200.0)

    def run(config, *extra, results=results_dir):
        ret = _run_cli(
            monkeypatch,
            "--mode", "perf", "--results-dir", str(results),
            "--roofline-targets", str(targets_file), "--config-name", config, *extra,
        )  # fmt: skip
        captured = capsys.readouterr()
        return ret, captured.out, captured.err

    return run


def test_shipped_roofline_targets_are_well_formed():
    # Loading validates every cell's status and throughput.
    targets = roofline_gate.load_roofline_targets(_ROOFLINE_TARGETS_PATH)
    raw = baseline_policy.load_json_object(_ROOFLINE_TARGETS_PATH)
    assert targets.targets
    bad_keys = [
        (name, key)
        for name, config in targets.targets.items()
        for key in config.cells
        if not check_regression.RESULT_FILENAME_RE.match(f"{key}.json")
    ]
    assert bad_keys == []
    # --config-name is a config stem, so every target and not_modeled entry
    # must match a checked-in config file.
    configs = _BASELINE_DIR.parents[1] / "configs"
    names = [*targets.targets, *targets.not_modeled]
    assert [n for n in names if not (configs / f"{n}.sh").is_file()] == []

    # Every v7x target must match its shell config's TP/DP device count,
    # half-as-many physical chips, and exact ISL:OSL x concurrency grid.
    for name, entry in raw["targets"].items():
        cfg = generate_roofline_targets.parse_benchmark_config(configs / f"{name}.sh")
        expected_devices = cfg.tp * cfg.dp
        assert entry["num_devices"] == expected_devices
        assert expected_devices % 2 == 0
        assert entry["num_chips"] == expected_devices // 2
        assert entry["sharding"]["tp"] == cfg.tp
        assert entry["sharding"]["dp"] == cfg.dp
        assert set(entry["cells"].keys()) == set(cfg.expected_cell_keys)
        for cell in entry["cells"].values():
            if cell["status"] != "oom":
                assert cell["schedule"] in ("mixed_pass", "serialized")
                assert isinstance(cell["binding"], str) and cell["binding"]
                for legacy_key in (
                    "tpot_ms",
                    "ttft_ms",
                    "decode_bound",
                    "prefill_bound",
                ):
                    assert legacy_key not in cell
        if cfg.random_range_ratio > 0.0:
            params = {a["parameter"] for a in entry["assumptions"]}
            assert "request_length_distribution" in params

    # PallasAttentionBackend pads 1 FP8 KV head per rank from 2 to 4 vectors,
    # so both c512 cells on tp8-dp1 need 67.5 GiB KV beside weights and OOM.
    tp8_cells = raw["targets"]["qwen3.5-397b-fp8-tp8-dp1-ep"]["cells"]
    for key in ("isl1024_osl8192_c512", "isl8192_osl1024_c512"):
        assert tp8_cells[key]["kv_cache_gib"] == pytest.approx(67.5)
        assert tp8_cells[key]["status"] == "oom"

    # GLM-5.2 uses sparse MLA (576 B/token under default SparseCore layouts)
    # and chunked-prefill cached-prefix averaging across ISL=8192.
    glm_cell = raw["targets"]["glm-5.2-fp8-dp16-ep"]["cells"]["isl8192_osl1024_c1024"]
    assert glm_cell["kv_cache_gib"] == pytest.approx(26.2024)
    assert glm_cell["output_token_throughput_per_chip"] == pytest.approx(5154.05)


def test_shipped_roofline_targets_match_generator(tmp_path, capsys):
    ret = generate_roofline_targets.main(
        ["--check", "--output", str(_ROOFLINE_TARGETS_PATH)]
    )
    captured = capsys.readouterr()
    assert ret == 0, captured.err
    assert "OK:" in captured.out

    # --check must fail when the file drifts from generated targets.
    stale = tmp_path / "stale.json"
    stale.write_text("{}\n", encoding="utf-8")
    assert generate_roofline_targets.main(["--check", "--output", str(stale)]) == 1
    assert "out of date" in capsys.readouterr().err

    # Pallas KV page sizing pads 1 FP8 KV head (2 vectors) up to 4 vectors,
    # matching the 2-head FP8 page size (262144 bytes per 256-token page).
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "gqa",
            block_size=256,
            num_kv_heads=1,
            head_size=256,
            cache_dtype_str="fp8",
        )
        == 262144
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "mla",
            block_size=1024,
            num_kv_heads=1,
            head_size=576,
            cache_dtype_str="fp8",
        )
        == 655360
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "sparse_mla",
            block_size=1024,
            num_kv_heads=1,
            head_size=576,
            cache_dtype_str="fp8",
        )
        == 589824
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "indexer",
            block_size=1024,
            num_kv_heads=1,
            head_size=128,
            cache_dtype_str="auto",
        )
        == 135168
    )


def test_parse_benchmark_config_defaults_kv_cache_dtype_to_fp8(tmp_path):
    omitted = tmp_path / "omitted.sh"
    omitted.write_text(
        'MODEL="Qwen/Qwen3.5-397B-A17B-FP8"\n'
        'ISL_OSL_CONFIGS="1024:8192"\n'
        'CONCURRENCY_OPTIONS="64"\n',
        encoding="utf-8",
    )
    assert generate_roofline_targets.parse_benchmark_config(omitted).kv_cache_dtype == (
        "fp8"
    )

    empty_val = tmp_path / "empty.sh"
    empty_val.write_text(
        'MODEL="Qwen/Qwen3.5-397B-A17B-FP8"\n'
        'KV_CACHE_DTYPE=""\n'
        'ISL_OSL_CONFIGS="1024:8192"\n'
        'CONCURRENCY_OPTIONS="64"\n',
        encoding="utf-8",
    )
    assert (
        generate_roofline_targets.parse_benchmark_config(empty_val).kv_cache_dtype
        == "fp8"
    )

    explicit = tmp_path / "explicit.sh"
    explicit.write_text(
        'MODEL="Qwen/Qwen3.5-397B-A17B-FP8"\n'
        'KV_CACHE_DTYPE="bfloat16"\n'
        'ISL_OSL_CONFIGS="1024:8192"\n'
        'CONCURRENCY_OPTIONS="64"\n',
        encoding="utf-8",
    )
    assert (
        generate_roofline_targets.parse_benchmark_config(explicit).kv_cache_dtype
        == "bfloat16"
    )


def test_exact_prefix_hit_rate_avoids_ceil_rounding_bump():
    for prior, chunk in ((0, 512), (512, 512), (3072, 512), (5632, 512), (6, 1)):
        total = prior + chunk
        hit_rate = generate_roofline_targets._exact_prefix_hit_rate(prior, chunk)
        assert max(1, math.ceil(total * max(0.0, 1.0 - hit_rate))) == chunk
        assert round(total * hit_rate) == prior


def test_pallas_kv_page_size_bytes_falls_back_when_torch_missing(monkeypatch):
    real_import = builtins.__import__

    def _missing_pkg(pkg_name: str):
        def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "vllm_torchtpu.layers.adapter.attention":
                raise ModuleNotFoundError(
                    f"No module named {pkg_name!r}", name=pkg_name
                )
            return real_import(name, globals, locals, fromlist, level)

        return _fake_import

    monkeypatch.delitem(
        sys.modules, "vllm_torchtpu.layers.adapter.attention", raising=False
    )
    monkeypatch.setattr(builtins, "__import__", _missing_pkg("torch"))
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "gqa",
            block_size=256,
            num_kv_heads=1,
            head_size=256,
            cache_dtype_str="fp8",
        )
        == 262144
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "mla",
            block_size=1024,
            num_kv_heads=1,
            head_size=576,
            cache_dtype_str="fp8",
        )
        == 655360
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "sparse_mla",
            block_size=1024,
            num_kv_heads=1,
            head_size=576,
            cache_dtype_str="fp8",
        )
        == 589824
    )
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "indexer",
            block_size=1024,
            num_kv_heads=1,
            head_size=128,
            cache_dtype_str="auto",
        )
        == 135168
    )

    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    assert (
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "sparse_mla",
            block_size=1024,
            num_kv_heads=1,
            head_size=576,
            cache_dtype_str="fp8",
        )
        == 655360
    )

    monkeypatch.setattr(builtins, "__import__", _missing_pkg("unexpected_dep"))
    with pytest.raises(ModuleNotFoundError, match="unexpected_dep"):
        generate_roofline_targets._pallas_kv_page_size_bytes(
            "gqa",
            block_size=256,
            num_kv_heads=1,
            head_size=256,
            cache_dtype_str="fp8",
        )


def test_cli_perf_roofline_reports_each_measured_cell(roofline_run, tmp_path):
    # 4 chips from the targets file: 3200 / 4 = 800.00 is 80.00% of 1000.00,
    # and 400 / 4 = 100.00 is 50.00% of 200.00.
    results_dir = tmp_path / "results"
    _write_perf_cell(results_dir, "isl1024_osl1024_c2", output_throughput=400.0)
    _write_perf_cell(results_dir, "isl1024_osl1024_c4", output_throughput=400.0)
    _write_perf_cell(results_dir, "isl1024_osl1024_c8")
    _write_perf_cell(results_dir, "isl512_osl512_c1", output_throughput=400.0)
    assert roofline_run("cfg") == (
        0,
        "\n## Roofline speed check (`cfg`, 4 physical chips, advisory)\n\n"
        + _ROOFLINE_TABLE
        + f"| `isl1024_osl1024_c1` | {_ROOFLINE_METRIC} | 800.00 | 1000.00 | 80.00% |"
        " ADVISORY |\n"
        f"| `isl1024_osl1024_c2` | {_ROOFLINE_METRIC} | 100.00 | 200.00 | 50.00% |"
        " ADVISORY (unverified) |\n"
        f"| `isl1024_osl1024_c4` | {_ROOFLINE_METRIC} | 0.00 | 0.00 | - |"
        " SKIP (oom) |\n"
        f"| `isl1024_osl1024_c8` | {_ROOFLINE_METRIC} | 0.00 | 500.00 | - | SKIP |\n"
        "| `isl512_osl512_c1` | (no roofline cell) | 0.00 | 0.00 | - | SKIP |\n"
        "\n" + _ROOFLINE_PASS,
        "",
    )


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(-5.0, id="negative"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
        pytest.param("bad", id="string"),
        pytest.param(True, id="bool"),
    ],
)
def test_cli_perf_roofline_skips_negative_and_non_finite_throughput(
    roofline_run, tmp_path, bad_value
):
    results_dir = tmp_path / "bad_tput"
    _write_perf_cell(results_dir, "isl1024_osl1024_c8", output_throughput=bad_value)
    assert roofline_run("cfg", results=results_dir) == (
        0,
        "\n## Roofline speed check (`cfg`, 4 physical chips, advisory)\n\n"
        + _ROOFLINE_TABLE
        + f"| `isl1024_osl1024_c8` | {_ROOFLINE_METRIC} | 0.00 | 500.00 | - | SKIP |\n"
        "\n" + _ROOFLINE_PASS,
        "",
    )


@pytest.mark.parametrize(
    ("config", "chip_flags", "chips", "per_chip", "percent", "expected_err"),
    [
        ("cfg", [], 4, "800.00", "80.00%", ""),
        ("cfg", ["--chips", "4"], 4, "800.00", "80.00%", ""),
        # Explicit chips win over the targets file and emit a note when different.
        (
            "cfg",
            ["--chips", "8"],
            8,
            "400.00",
            "40.00%",
            "NOTE: using 8 chips (modeled on 4 chips)\n",
        ),
        ("cfg-no-chips", ["--chips", "2"], 2, "1600.00", "160.00%", ""),
    ],
)
def test_cli_perf_roofline_chip_count(
    roofline_run, config, chip_flags, chips, per_chip, percent, expected_err
):
    assert roofline_run(config, *chip_flags) == (
        0,
        f"\n## Roofline speed check (`{config}`, {chips} physical chips, advisory)\n\n"
        + _ROOFLINE_TABLE
        + f"| `isl1024_osl1024_c1` | {_ROOFLINE_METRIC} | {per_chip} | 1000.00 |"
        f" {percent} | ADVISORY |\n\n" + _ROOFLINE_PASS,
        expected_err,
    )


@pytest.mark.parametrize(
    ("config", "expected_note"),
    [
        (
            "cfg-1p1d",
            "\n## Roofline speed check (`cfg-1p1d`: not modeled)\n\n"
            "NOTE: `cfg-1p1d` is not modeled in roofline targets"
            " (disaggregated: No model.)\n\n",
        ),
        (
            "nope",
            "\n## Roofline speed check (`nope`: not modeled)\n\n"
            "NOTE: `nope` is not modeled in roofline targets"
            " (not_listed: Config is not listed in roofline targets.)\n\n",
        ),
    ],
)
def test_cli_perf_roofline_not_modeled_and_unlisted(
    roofline_run, tmp_path, monkeypatch, config, expected_note
):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir(exist_ok=True)
    # Without --baseline, a not-modeled or unlisted config skips load_perf_results.
    with monkeypatch.context() as mp:
        mp.setattr(
            check_regression,
            "load_perf_results",
            lambda _d: pytest.fail("load_perf_results should not run"),
        )
        assert roofline_run(config, results=empty_dir) == (
            0,
            expected_note + _ROOFLINE_PASS,
            "",
        )

    # With --baseline, an empty results directory must still exit 2.
    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": 3200.0}})
    )
    assert roofline_run(
        config, "--baseline", str(baseline_file), results=empty_dir
    ) == (
        2,
        "",
        f"ERROR: no isl*_osl*_c*.json files found in {empty_dir}\n",
    )

    # With --baseline and valid results, check_perf runs and prints the
    # regression table alongside the not-modeled note, preserving the exit code.
    ret, out, err = roofline_run(config, "--baseline", str(baseline_file))
    assert (ret, err) == (0, "")
    assert out.startswith("\n## Perf regression check (tolerance: 5.00%)\n")
    assert out.endswith(expected_note + "PASS: all gated metrics within tolerance.\n")

    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": 4000.0}})
    )
    ret, out, err = roofline_run(config, "--baseline", str(baseline_file))
    assert (ret, err) == (1, "FAILED: 1 metric(s) regressed beyond 5.00%\n")
    assert out.startswith("\n## Perf regression check (tolerance: 5.00%)\n")
    assert out.endswith(expected_note)

    # A modeled config has a table to fill, so it needs result files.
    assert roofline_run("cfg", results=empty_dir) == (
        2,
        "",
        f"ERROR: no isl*_osl*_c*.json files found in {empty_dir}\n",
    )


@pytest.mark.parametrize(
    ("config", "flags", "error"),
    [
        (
            "cfg-no-chips",
            [],
            "chip count required for roofline check of 'cfg-no-chips'",
        ),
        ("cfg", ["--chips", "0"], "--chips must be a positive integer, got 0"),
        ("cfg", ["--chips", "-2"], "--chips must be a positive integer, got -2"),
    ],
)
def test_cli_perf_roofline_setup_errors_exit_2_before_any_table(
    roofline_run, tmp_path, config, flags, error
):
    # The baseline would pass; the error still wins and no table is printed.
    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": 3200.0}})
    )
    assert roofline_run(config, *flags, "--baseline", str(baseline_file)) == (
        2,
        "",
        f"ERROR: {error}\n",
    )


def test_cli_perf_roofline_runs_beside_the_baseline_check(roofline_run, tmp_path):
    baseline_file = tmp_path / "perf.baseline.json"
    roofline_table = (
        "\n## Roofline speed check (`cfg`, 4 physical chips, advisory)\n\n"
        + _ROOFLINE_TABLE
        + f"| `isl1024_osl1024_c1` | {_ROOFLINE_METRIC} | 800.00 | 1000.00 | 80.00% |"
        " ADVISORY |\n\n"
    )

    def run(baseline_throughput):
        baseline_file.write_text(
            json.dumps(
                {"isl1024_osl1024_c1": {"output_token_throughput": baseline_throughput}}
            )
        )
        return roofline_run("cfg", "--baseline", str(baseline_file))

    ret, out, err = run(3200.0)
    assert (ret, err) == (0, "")
    assert out.startswith("\n## Perf regression check (tolerance: 5.00%)\n")
    assert out.endswith(roofline_table + "PASS: all gated metrics within tolerance.\n")

    # A failing baseline check exits 1; the roofline table is still printed.
    ret, out, err = run(4000.0)
    assert (ret, err) == (1, "FAILED: 1 metric(s) regressed beyond 5.00%\n")
    assert out.endswith(roofline_table)


def test_cli_perf_roofline_reads_the_shipped_targets(tmp_path, monkeypatch, capsys):
    # glm-5.2-fp8-dp16-ep is modeled on 8 chips in the shipped file.
    _write_perf_cell(tmp_path, "isl8192_osl1024_c1024", output_throughput=8000.0)
    ret = _run_cli(
        monkeypatch,
        "--mode", "perf", "--results-dir", str(tmp_path),
        "--roofline-targets", str(_ROOFLINE_TARGETS_PATH),
        "--config-name", "glm-5.2-fp8-dp16-ep",
    )  # fmt: skip
    assert ret == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "\n## Roofline speed check (`glm-5.2-fp8-dp16-ep`, 8 physical chips,"
        " advisory)\n"
    )
    assert f"| `isl8192_osl1024_c1024` | {_ROOFLINE_METRIC} | 1000.00 |" in out


def test_load_roofline_targets_defaults(tmp_path):
    path = tmp_path / "targets.json"
    cells = {
        "x": {_ROOFLINE_METRIC: 5},
        # oom cells always normalize throughput to 0.0 (never negative).
        "y": {_ROOFLINE_METRIC: -10.0, "status": "oom"},
    }
    path.write_text(json.dumps({"targets": {"c": {"cells": cells}}}))
    # No num_chips, status ok, and no not_modeled map.
    assert roofline_gate.load_roofline_targets(path) == (
        {"c": (None, {"x": (5.0, "ok"), "y": (0.0, "oom")})},
        {},
    )
    path.write_text(
        json.dumps(
            {
                "targets": {},
                "not_modeled": {
                    "c": {"reason": "r"},
                    "d": {"reason": "r2", "detail": None},
                },
            }
        )
    )
    assert roofline_gate.load_roofline_targets(path) == (
        {},
        {"c": ("r", ""), "d": ("r2", "")},
    )


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, "cannot read roofline targets {path}: "),
        ("{not json", "cannot read roofline targets {path}: "),
        ([], "roofline targets {path} must hold a JSON object"),
        ({"targets": []}, "{path} must hold an object with a 'targets' map"),
        ({"targets": {"c": []}}, "roofline config 'c' must be an object"),
        (
            {"targets": {"c": {"num_chips": 0, "cells": {}}}},
            "c.num_chips must be a positive integer, got 0",
        ),
        (
            {"targets": {"c": {"num_chips": True, "cells": {}}}},
            "c.num_chips must be a positive integer, got True",
        ),
        ({"targets": {"c": {"cells": {}}}}, "c.cells must be a non-empty object"),
        ({"targets": {"c": {"cells": {"x": 1}}}}, "c.cells.x must be an object"),
        (
            {"targets": {"c": {"cells": {"x": {"status": "bad"}}}}},
            "c.cells.x.status must be one of ('ok', 'unverified', 'oom'), got 'bad'",
        ),
        (
            {"targets": {"c": {"cells": {"x": {_ROOFLINE_METRIC: 0}}}}},
            "c.cells.x.output_token_throughput_per_chip must be positive",
        ),
        (
            {"targets": {"c": {"cells": {"x": {"status": "unverified"}}}}},
            "c.cells.x.output_token_throughput_per_chip must be positive",
        ),
        # Non-standard JSON NaN is rejected at load time.
        (
            {"targets": {"c": {"cells": {"x": {_ROOFLINE_METRIC: float("nan")}}}}},
            "cannot read roofline targets {path}: non-standard JSON constant 'NaN'",
        ),
        (
            {"targets": {"c": {"cells": {"x": {_ROOFLINE_METRIC: True}}}}},
            "c.cells.x.output_token_throughput_per_chip must be positive",
        ),
        ({"targets": {}, "not_modeled": []}, "{path}: 'not_modeled' must be an object"),
        (
            {"targets": {}, "not_modeled": {"c": "why"}},
            "{path}: not_modeled.c must be an object",
        ),
        (
            {"targets": {}, "not_modeled": {"c": {"reason": " "}}},
            "{path}: not_modeled.c.reason must be non-empty",
        ),
        (
            {"targets": {}, "not_modeled": {"c": {"reason": "r", "detail": 123}}},
            "{path}: not_modeled.c.detail must be a string",
        ),
        (
            {
                "targets": {"dup": {"cells": {"x": {_ROOFLINE_METRIC: 10}}}},
                "not_modeled": {"dup": {"reason": "r"}},
            },
            "{path}: config(s) listed in both 'targets' and 'not_modeled': 'dup'",
        ),
    ],
)
def test_load_roofline_targets_rejects_malformed(tmp_path, content, error):
    path = tmp_path / "targets.json"
    if content is not None:
        path.write_text(content if isinstance(content, str) else json.dumps(content))
    with pytest.raises(ValueError) as exc_info:
        roofline_gate.load_roofline_targets(path)
    assert str(exc_info.value).startswith(error.format(path=path))


# --- Blocking roofline speed gate ---


@pytest.mark.parametrize("ratio", ["0", "-0.5", "nan", "inf"])
def test_cli_rejects_invalid_roofline_ratios(tmp_path, monkeypatch, capsys, ratio):
    run_dir = tmp_path / "run"
    _write_perf_cell(run_dir, "isl1024_osl8192_c64", output_throughput=4104.096)
    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        str(run_dir),
        "--roofline-targets",
        str(_ROOFLINE_TARGETS_PATH),
        "--config-name",
        "qwen3.5-397b-fp8-tp1-dp8-ep",
        "--min-roofline-ratio",
        ratio,
    )
    assert ret == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--min-roofline-ratio must be a positive finite number" in captured.err


def test_cli_perf_min_roofline_ratio_and_unverified_gate(tmp_path, monkeypatch, capsys):
    # Blocking mode fails a target cell without a result, so every other cell
    # of qwen3.5-397b-fp8-tp1-dp8-ep runs at 100% of its roofline on 4 chips.
    run_dir = tmp_path / "qwen"
    qwen = roofline_gate.load_roofline_targets(_ROOFLINE_TARGETS_PATH).targets[
        "qwen3.5-397b-fp8-tp1-dp8-ep"
    ]
    for key, cell in qwen.cells.items():
        _write_perf_cell(
            run_dir, key, output_throughput=cell.output_token_throughput_per_chip * 4
        )
    target = qwen.cells["isl1024_osl8192_c64"].output_token_throughput_per_chip
    # 80.00% of target on 4 chips -> exact threshold PASS.
    _write_perf_cell(run_dir, "isl1024_osl8192_c64", output_throughput=target * 4 * 0.8)
    base_argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(run_dir),
        "--roofline-targets",
        str(_ROOFLINE_TARGETS_PATH),
        "--config-name",
        "qwen3.5-397b-fp8-tp1-dp8-ep",
        "--chips",
        "4",
        "--min-roofline-ratio",
        "0.8",
    ]
    assert _run_cli(monkeypatch, *base_argv) == 0
    out = capsys.readouterr().out
    assert f"| {target * 0.8:.2f} | {target:.2f} | 80.00% | PASS |" in out
    assert out.endswith("PASS: all gated metrics within tolerance.\n")

    # 70.00% of target -> FAIL with config, metric, measured, target.
    _write_perf_cell(run_dir, "isl1024_osl8192_c64", output_throughput=target * 4 * 0.7)
    assert _run_cli(monkeypatch, *base_argv) == 1
    err = capsys.readouterr().err
    assert (
        "FAILED: config=qwen3.5-397b-fp8-tp1-dp8-ep cell=isl1024_osl8192_c64 "
        "metric=output_token_throughput_per_chip "
        f"measured={target * 0.7:.2f} tok/s/chip (70.00%) "
        f"target>={target * 0.8:.2f} tok/s/chip (80.00% of {target:.2f})" in err
    )

    # An unverified target cell (200.0 tok/s/chip on 16 chips) at 50.00%
    # stays advisory unless --enforce-unverified-rooflines is passed.
    unverified_targets = tmp_path / "unverified_targets.json"
    unverified_targets.write_text(
        json.dumps(
            {
                "targets": {
                    "unverified-cfg": {
                        "num_chips": 16,
                        "cells": {
                            "isl8192_osl1024_c1": {
                                _ROOFLINE_METRIC: 200.0,
                                "status": "unverified",
                            }
                        },
                    }
                },
                "not_modeled": {},
            }
        )
    )
    unverified_dir = tmp_path / "unverified"
    _write_perf_cell(unverified_dir, "isl8192_osl1024_c1", output_throughput=1600.0)
    unverified_argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(unverified_dir),
        "--roofline-targets",
        str(unverified_targets),
        "--config-name",
        "unverified-cfg",
        "--chips",
        "16",
        "--min-roofline-ratio",
        "0.8",
    ]
    assert _run_cli(monkeypatch, *unverified_argv) == 0
    out = capsys.readouterr().out
    assert "ADVISORY (unverified)" in out
    assert out.endswith(_ROOFLINE_PASS)

    assert (
        _run_cli(monkeypatch, *unverified_argv, "--enforce-unverified-rooflines") == 1
    )
    captured = capsys.readouterr()
    assert "| FAIL (unverified) |" in captured.out
    assert (
        "FAILED: config=unverified-cfg cell=isl8192_osl1024_c1 "
        "metric=output_token_throughput_per_chip "
        "measured=100.00 tok/s/chip (50.00%) "
        "target>=160.00 tok/s/chip (80.00% of 200.00)" in captured.err
    )


def test_cli_perf_blocking_roofline_zero_match_and_all_oom_exit_2_without_table(
    roofline_run, tmp_path
):
    # Even when --baseline would print a perf table, exit 2 prints no stdout.
    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps(
            {
                "isl512_osl512_c1": {"output_token_throughput": 500.0},
                "isl1024_osl1024_c4": {"output_token_throughput": 500.0},
            }
        )
    )

    mismatch_dir = tmp_path / "mismatch"
    _write_perf_cell(mismatch_dir, "isl512_osl512_c1", output_throughput=500.0)
    ret, out, err = roofline_run(
        "cfg",
        "--baseline",
        str(baseline_file),
        "--min-roofline-ratio",
        "0.8",
        results=mismatch_dir,
    )
    assert ret == 2
    assert out == ""
    assert "no non-oom measured cells match roofline targets for 'cfg'" in err

    # Only matching an oom cell also exits 2 (never vacuous exit 0).
    oom_dir = tmp_path / "oom_only"
    _write_perf_cell(oom_dir, "isl1024_osl1024_c4", output_throughput=500.0)
    ret, out, err = roofline_run(
        "cfg",
        "--baseline",
        str(baseline_file),
        "--min-roofline-ratio",
        "0.8",
        results=oom_dir,
    )
    assert ret == 2
    assert out == ""
    assert "no non-oom measured cells match roofline targets for 'cfg'" in err

    # Advisory mode (without --min-roofline-ratio or --baseline) exits 0 on
    # both zero-match and oom-only directories.
    ret, out, err = roofline_run("cfg", results=mismatch_dir)
    assert (ret, err) == (0, "")
    assert "| (no roofline cell) |" in out
    assert out.endswith(_ROOFLINE_PASS)

    ret, out, err = roofline_run("cfg", results=oom_dir)
    assert (ret, err) == (0, "")
    assert "| SKIP (oom) |" in out
    assert out.endswith(_ROOFLINE_PASS)


def test_cli_perf_blocking_roofline_fails_gated_cells_without_results(roofline_run):
    # Only c1 has a result (3200 / 4 = 800.00, 80.00% of 1000.00). In blocking
    # mode the gated c8 target fails like check_perf's (no result); the
    # unverified c2 is gated only when enforced, and the oom c4 never is.
    missing_c8 = (
        f"| `isl1024_osl1024_c8` | {_ROOFLINE_METRIC} | 0.00 | 500.00 | - | "
        "FAIL (no result file) |"
    )
    ret, out, err = roofline_run("cfg", "--min-roofline-ratio", "0.8")
    assert ret == 1
    assert f"| `isl1024_osl1024_c1` | {_ROOFLINE_METRIC} | 800.00 |" in out
    assert missing_c8 in out
    assert "isl1024_osl1024_c2" not in out
    assert "isl1024_osl1024_c4" not in out
    assert err == (
        f"FAILED: config=cfg cell=isl1024_osl1024_c8 metric={_ROOFLINE_METRIC} "
        "measured=invalid (no result file) "
        "target>=400.00 tok/s/chip (80.00% of 500.00)\n"
    )

    ret, out, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", "--enforce-unverified-rooflines"
    )
    assert ret == 1
    assert [line.split()[2] for line in err.splitlines()] == [
        "cell=isl1024_osl1024_c2",
        "cell=isl1024_osl1024_c8",
    ]

    # Advisory mode still lists measured cells only.
    ret, out, _ = roofline_run("cfg")
    assert ret == 0
    assert "isl1024_osl1024_c8" not in out


@pytest.mark.parametrize(
    ("payload", "expected_reason"),
    [
        ({"completed": 0}, "missing or invalid output_throughput"),
        (
            {"completed": 64, "output_throughput": float("nan")},
            "missing or invalid output_throughput",
        ),
        (
            {"completed": 64, "output_throughput": "bad"},
            "missing or invalid output_throughput",
        ),
        ({"completed": 64, "output_throughput": -5.0}, "negative output_throughput"),
    ],
)
def test_cli_perf_roofline_invalid_output_throughput_fails_gate(
    tmp_path, monkeypatch, capsys, payload, expected_reason
):
    # A cell with missing, non-finite, or negative output_throughput stays SKIP
    # when ungated, and fails with the exact reason when --min-roofline-ratio gates it.
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    (broken_dir / "isl1024_osl8192_c64.json").write_text(json.dumps(payload))
    argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(broken_dir),
        "--roofline-targets",
        str(_ROOFLINE_TARGETS_PATH),
        "--config-name",
        "qwen3.5-397b-fp8-tp1-dp8-ep",
        "--chips",
        "4",
    ]
    assert _run_cli(monkeypatch, *argv) == 0
    assert "| SKIP |" in capsys.readouterr().out

    assert _run_cli(monkeypatch, *argv, "--min-roofline-ratio", "0.8") == 1
    captured = capsys.readouterr()
    target = (
        roofline_gate.load_roofline_targets(_ROOFLINE_TARGETS_PATH)
        .targets["qwen3.5-397b-fp8-tp1-dp8-ep"]
        .cells["isl1024_osl8192_c64"]
        .output_token_throughput_per_chip
    )
    assert f"| FAIL ({expected_reason}) |" in captured.out
    assert (
        "FAILED: config=qwen3.5-397b-fp8-tp1-dp8-ep cell=isl1024_osl8192_c64 "
        "metric=output_token_throughput_per_chip "
        f"measured=invalid ({expected_reason}) "
        f"target>={target * 0.8:.2f} tok/s/chip (80.00% of {target:.2f})"
        in captured.err
    )


@pytest.mark.parametrize(
    "config_name",
    ["kimi-k3-tp8-dp4-ep-1p1d", "kimi-k3-tp32-ep", "unlisted-config"],
)
def test_cli_perf_not_modeled_with_min_roofline_ratio_stays_advisory(
    tmp_path, monkeypatch, capsys, config_name
):
    # Passing --min-roofline-ratio on a checked-in not_modeled or unlisted
    # config prints the advisory completion message instead of claiming gated
    # metrics passed.
    disagg_dir = tmp_path / f"not_modeled_{config_name}"
    disagg_dir.mkdir()
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(disagg_dir),
            "--roofline-targets",
            str(_ROOFLINE_TARGETS_PATH),
            "--config-name",
            config_name,
            "--min-roofline-ratio",
            "0.8",
        )
        == 0
    )
    assert "PASS: advisory speed checks complete." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("base_tput", "roof_ratio", "expected_rc", "expected_err_fragments"),
    [
        pytest.param(3200.0, "0.8", 0, [], id="both_pass"),
        pytest.param(4000.0, "0.8", 1, ["metric(s) regressed"], id="baseline_fails"),
        pytest.param(3200.0, "0.9", 1, ["cell=isl1024_osl1024_c1"], id="roof_fails"),
        pytest.param(
            4000.0,
            "0.9",
            1,
            ["metric(s) regressed", "cell=isl1024_osl1024_c1"],
            id="both_fail",
        ),
    ],
)
def test_cli_perf_combined_baseline_and_roofline_gates(
    roofline_run, tmp_path, base_tput, roof_ratio, expected_rc, expected_err_fragments
):
    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": base_tput}})
    )
    # The other gated cfg cell, at 100% of its roofline and outside the baseline.
    _write_perf_cell(
        tmp_path / "results", "isl1024_osl1024_c8", output_throughput=2000.0
    )
    ret, out, err = roofline_run(
        "cfg",
        "--baseline",
        str(baseline_file),
        "--chips",
        "4",
        "--min-roofline-ratio",
        roof_ratio,
    )
    assert ret == expected_rc
    assert "## Perf regression check" in out
    assert "## Roofline speed check" in out
    for fragment in expected_err_fragments:
        assert fragment in err
    if expected_rc == 0:
        assert err == ""
        assert out.endswith("PASS: all gated metrics within tolerance.\n")


def test_cli_perf_truncated_result_file_exits_2_with_filename(
    tmp_path, monkeypatch, capsys
):
    """A truncated perf JSON names the file in ValueError and exits 2."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    bad_file = results_dir / "isl1024_osl1024_c1.json"
    bad_file.write_text('{"output_throughput": 100.0,\n')
    with pytest.raises(ValueError, match=f"cannot read {re.escape(str(bad_file))}: "):
        check_regression.load_perf_results(results_dir)

    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": 100.0}})
    )
    ret = _run_cli(
        monkeypatch,
        "--mode", "perf",
        "--results-dir", str(results_dir),
        "--baseline", str(baseline_file),
    )  # fmt: skip
    captured = capsys.readouterr()
    assert ret == 2
    assert captured.out == ""
    assert captured.err.startswith(f"ERROR: cannot read {bad_file}: ")

    bad_file.write_text("[]")
    with pytest.raises(
        ValueError, match=f"cannot read {re.escape(str(bad_file))}: expected a JSON"
    ):
        check_regression.load_perf_results(results_dir)


def test_cli_perf_blocking_roofline_checks_completion_floor(roofline_run, tmp_path):
    """Gated roofline cells fail below COMPLETION_FLOOR_RATIO * num_prompts."""
    results_dir = tmp_path / "completion"
    # Populate the second gated cell in _TARGETS ("cfg") cleanly.
    _write_perf_cell(results_dir, "isl1024_osl1024_c8", output_throughput=2000.0)

    # 3/64 completed with 80% throughput fails the blocking gate.
    _write_perf_cell(
        results_dir,
        "isl1024_osl1024_c1",
        output_throughput=3200.0,
        completed=3,
        num_prompts=64,
    )
    ret, out, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "| 800.00 | 1000.00 | 80.00% | FAIL (incomplete) |" in out
    assert (
        err == "FAILED: config=cfg cell=isl1024_osl1024_c1 metric=completed "
        "completed=3/64 (4.69%) target>=95.00%\n"
    )

    # Advisory mode (no --min-roofline-ratio) does not fail on incomplete cells.
    ret, out, err = roofline_run("cfg", results=results_dir)
    assert (ret, err) == (0, "")
    assert "| 800.00 | 1000.00 | 80.00% | ADVISORY |" in out

    # Failing both throughput and completion reports both FAILED lines and
    # labels the row FAIL (throughput, incomplete).
    _write_perf_cell(
        results_dir,
        "isl1024_osl1024_c1",
        output_throughput=2000.0,
        completed=3,
        num_prompts=64,
    )
    ret, out, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "| 500.00 | 1000.00 | 50.00% | FAIL (throughput, incomplete) |" in out
    assert "metric=output_token_throughput_per_chip" in err
    assert "metric=completed completed=3/64 (4.69%) target>=95.00%" in err

    # Same combined failure on an enforced unverified cell appends unverified.
    _write_perf_cell(
        results_dir,
        "isl1024_osl1024_c2",
        output_throughput=400.0,
        completed=3,
        num_prompts=64,
    )
    ret, out, err = roofline_run(
        "cfg",
        "--min-roofline-ratio",
        "0.8",
        "--enforce-unverified-rooflines",
        results=results_dir,
    )
    assert ret == 1
    assert (
        "| 100.00 | 200.00 | 50.00% | FAIL (throughput, incomplete, unverified) |"
        in out
    )
    (results_dir / "isl1024_osl1024_c2.json").unlink()

    # 60/64 (93.75%) still fails; 61/64 (95.31%) passes.
    _write_perf_cell(
        results_dir,
        "isl1024_osl1024_c1",
        output_throughput=3200.0,
        completed=60,
        num_prompts=64,
    )
    ret, _, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "completed=60/64 (93.75%) target>=95.00%" in err

    _write_perf_cell(
        results_dir,
        "isl1024_osl1024_c1",
        output_throughput=3200.0,
        completed=61,
        num_prompts=64,
    )
    ret, out, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert (ret, err) == (0, "")
    assert "| 800.00 | 1000.00 | 80.00% | PASS |" in out
    assert out.endswith("PASS: all gated metrics within tolerance.\n")

    # Missing num_prompts fails closed when gated, but stays ADVISORY when ungated.
    (results_dir / "isl1024_osl1024_c1.json").write_text(
        json.dumps({"output_throughput": 3200.0, "completed": 64})
    )
    ret, out, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "| 800.00 | 1000.00 | 80.00% | FAIL (incomplete) |" in out
    assert (
        err == "FAILED: config=cfg cell=isl1024_osl1024_c1 metric=completed "
        "missing num_prompts\n"
    )

    ret, out, err = roofline_run("cfg", results=results_dir)
    assert (ret, err) == (0, "")
    assert "| 800.00 | 1000.00 | 80.00% | ADVISORY |" in out

    # Missing completed or non-positive num_prompts also fails when gated.
    (results_dir / "isl1024_osl1024_c1.json").write_text(
        json.dumps({"output_throughput": 3200.0, "num_prompts": 64})
    )
    ret, _, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "completed=invalid (None) for num_prompts=64 target>=95.00%" in err

    (results_dir / "isl1024_osl1024_c1.json").write_text(
        json.dumps({"output_throughput": 3200.0, "completed": 0, "num_prompts": 0})
    )
    ret, _, err = roofline_run(
        "cfg", "--min-roofline-ratio", "0.8", results=results_dir
    )
    assert ret == 1
    assert "invalid num_prompts (0)" in err


def test_cli_perf_blocking_roofline_shipped_v7x_baselines_pass(
    tmp_path, monkeypatch, capsys
):
    """All 4 checked-in modeled v7x baselines clear --min-roofline-ratio 0.04."""
    v7x_dir = _ROOFLINE_TARGETS_PATH.parent
    shipped = roofline_gate.load_roofline_targets(_ROOFLINE_TARGETS_PATH)
    assert len(shipped.targets) == 4
    for config_name in sorted(shipped.targets):
        baseline_path = v7x_dir / f"{config_name}.baseline.json"
        baseline = baseline_policy.load_json_object(baseline_path)
        results_dir = tmp_path / config_name
        results_dir.mkdir()
        for cell_key, metrics in baseline_policy.gated_entries(baseline).items():
            (results_dir / f"{cell_key}.json").write_text(
                json.dumps(
                    {
                        "output_throughput": metrics["output_token_throughput"],
                        "completed": metrics["completed"],
                        "num_prompts": metrics["num_prompts"],
                    }
                )
            )
        ret = _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(results_dir),
            "--roofline-targets",
            str(_ROOFLINE_TARGETS_PATH),
            "--config-name",
            config_name,
            "--min-roofline-ratio",
            "0.04",
        )
        captured = capsys.readouterr()
        assert ret == 0, f"{config_name} failed:\n{captured.out}\n{captured.err}"
        assert captured.err == ""
        assert captured.out.endswith("PASS: all gated metrics within tolerance.\n")


# --- AgentX GPU reference speed gate ---

_GPU_REF = [
    {"p90_interactivity": 64.0, "out_tok_s_per_gpu": 40.0},
    {"p90_interactivity": 32.0, "out_tok_s_per_gpu": 60.0},
]


def _write_aiperf_export(
    root,
    conc,
    output_tput,
    itl_p90_ms,
    *,
    unit="ms",
    request_count=100.0,
    error_request_count=None,
    input_config_conc=None,
):
    out_dir = root / f"conc_{conc}" / "aiperf_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "output_token_throughput": {"unit": "tokens/sec", "avg": output_tput},
        "inter_token_latency": {"unit": unit, "p90": itl_p90_ms},
        "input_config": {
            "phases": [
                {
                    "kind": "profiling",
                    "concurrency": (
                        conc if input_config_conc is None else input_config_conc
                    ),
                }
            ]
        },
    }
    if request_count is not None:
        payload["request_count"] = {"unit": "requests", "avg": request_count}
    if error_request_count is not None:
        payload["error_request_count"] = {
            "unit": "requests",
            "avg": error_request_count,
        }
    (out_dir / "profile_export_aiperf.json").write_text(json.dumps(payload))


def _write_agentx_aggregate(
    root,
    label,
    conc,
    output_tput,
    p90_intvty,
    *,
    num_requests_successful=100,
    error_dropped=0,
    warmup_dropped=10,
):
    root.mkdir(parents=True, exist_ok=True)
    records_total = num_requests_successful + error_dropped + warmup_dropped
    payload = {
        "conc": conc,
        "num_requests_total": records_total,
        "num_requests_successful": num_requests_successful,
        "request_accounting": {
            "records_total": records_total,
            "records_profiled": num_requests_successful,
            "records_dropped_total": error_dropped + warmup_dropped,
            "records_warmup_dropped": warmup_dropped,
            "records_error_dropped": error_dropped,
            "error_categories": {},
        },
        "request_metrics": {
            "throughput": {
                "output": {"tokens_per_second": output_tput},
                "per_gpu": {"output_tput_tps": 999999.0},
            },
            "latency": {"intvty": {"p90": p90_intvty}},
        },
    }
    (root / f"{label}_c{conc}.json").write_text(json.dumps(payload))


def test_shared_helpers_and_gate_module_boundaries():
    """Shared regex and numeric/floor helpers live once without cross-gate imports."""
    assert check_regression.RESULT_FILENAME_RE is agentx_points.SPEED_GRID_FILENAME_RE
    assert not hasattr(baseline_policy, "RESULT_FILENAME_RE")
    assert not hasattr(agentx_gate, "roofline_gate")
    assert baseline_policy.finite_number(True) is None
    assert baseline_policy.finite_number(float("nan")) is None
    assert baseline_policy.finite_number(42) == 42.0
    assert baseline_policy.positive_number(1.5, "x") == 1.5
    assert baseline_policy.check_completion_floor(95, 100) is None
    assert (
        baseline_policy.check_completion_floor(94, 100)
        == "completed=94/100 (94.00%) target>=95.00%"
    )
    assert (
        baseline_policy.check_completion_floor(0, 0)
        == "completed=0/0 (0.00%) target>=95.00%"
    )


@pytest.mark.parametrize("ratio", ["0", "-0.5", "nan", "inf"])
def test_cli_rejects_invalid_agentx_gpu_ratios(tmp_path, monkeypatch, capsys, ratio):
    run_dir = tmp_path / "run"
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    _write_agentx_aggregate(run_dir, "agentx", conc=4, output_tput=352.0, p90_intvty=40)
    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        str(run_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
        "--min-gpu-ratio",
        ratio,
    )
    assert ret == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--min-gpu-ratio must be a positive finite number" in captured.err


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_GPU_REF, id="list"),
        pytest.param({"points": _GPU_REF, "source": "reference"}, id="points_object"),
    ],
)
def test_interpolate_gpu_reference(tmp_path, payload):
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(payload))
    curve = agentx_gate.load_gpu_reference(ref_file)
    assert [p.p90_interactivity for p in curve] == [32.0, 64.0]
    assert agentx_gate.interpolate_gpu_reference(curve, 32.0) == 60.0
    assert agentx_gate.interpolate_gpu_reference(curve, 64.0) == 40.0
    assert agentx_gate.interpolate_gpu_reference(curve, 40.0) == pytest.approx(
        55.0, abs=1e-12
    )
    # Below the curve's lowest interactivity clamps to the lowest point; above skips.
    assert agentx_gate.interpolate_gpu_reference(curve, 31.0) == 60.0
    assert agentx_gate.interpolate_gpu_reference(curve, 20.0) == 60.0
    assert agentx_gate.interpolate_gpu_reference(curve, 65.0) is None
    assert agentx_gate.interpolate_gpu_reference(curve, 0.0) is None
    assert agentx_gate.interpolate_gpu_reference(curve, -5.0) is None
    assert agentx_gate.interpolate_gpu_reference(curve, float("nan")) is None
    assert agentx_gate.interpolate_gpu_reference(curve, float("inf")) is None


def test_interpolate_gpu_reference_multi_point_non_collinear(tmp_path):
    """Multi-point Pareto curves interpolate each interior segment piecewise."""
    # Unsorted 3-point non-collinear curve:
    # (20, 100) -> (40, 80) has slope -1.0; (40, 80) -> (80, 20) has slope -1.5.
    # Direct endpoint interpolation between (20, 100) and (80, 20) would yield
    # 86.67 at x=30 and 46.67 at x=60 instead of 90.0 and 50.0.
    ref_file = tmp_path / "gpu_ref_3pt.json"
    ref_file.write_text(
        json.dumps(
            [
                {"p90_interactivity": 80.0, "out_tok_s_per_gpu": 20.0},
                {"p90_interactivity": 20.0, "out_tok_s_per_gpu": 100.0},
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 80.0},
            ]
        )
    )
    curve = agentx_gate.load_gpu_reference(ref_file)
    assert [p.p90_interactivity for p in curve] == [20.0, 40.0, 80.0]
    assert agentx_gate.interpolate_gpu_reference(curve, 30.0) == pytest.approx(
        90.0, abs=1e-12
    )
    assert agentx_gate.interpolate_gpu_reference(curve, 40.0) == pytest.approx(
        80.0, abs=1e-12
    )
    assert agentx_gate.interpolate_gpu_reference(curve, 60.0) == pytest.approx(
        50.0, abs=1e-12
    )
    assert agentx_gate.interpolate_gpu_reference(curve, 19.0) == 100.0
    assert agentx_gate.interpolate_gpu_reference(curve, 81.0) is None


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, "cannot read GPU reference {path}: "),
        ("{not json", "cannot read GPU reference {path}: "),
        ("[]", "{path} must be a non-empty list of reference points"),
        ({"points": []}, "{path} must be a non-empty list of reference points"),
        ('"not-a-list"', "{path} must be a non-empty list of reference points"),
        (["not-an-object"], "{path}[0] must be an object"),
        (
            [{"p90_interactivity": 0, "out_tok_s_per_gpu": 50.0}],
            "{path}[0].p90_interactivity must be a positive finite number",
        ),
        (
            [{"p90_interactivity": -5.0, "out_tok_s_per_gpu": 50.0}],
            "{path}[0].p90_interactivity must be a positive finite number",
        ),
        (
            [{"p90_interactivity": True, "out_tok_s_per_gpu": 50.0}],
            "{path}[0].p90_interactivity must be a positive finite number",
        ),
        (
            [{"p90_interactivity": 40.0, "out_tok_s_per_gpu": 0}],
            "{path}[0].out_tok_s_per_gpu must be a positive finite number",
        ),
        (
            [{"p90_interactivity": 40.0, "out_tok_s_per_gpu": False}],
            "{path}[0].out_tok_s_per_gpu must be a positive finite number",
        ),
        (
            '[{"p90_interactivity": NaN, "out_tok_s_per_gpu": 50.0}]',
            "cannot read GPU reference {path}: non-standard JSON constant 'NaN'",
        ),
        (
            '[{"p90_interactivity": 40.0, "out_tok_s_per_gpu": Infinity}]',
            "cannot read GPU reference {path}: non-standard JSON constant 'Infinity'",
        ),
        (
            [
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 50.0},
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 60.0},
            ],
            "{path}: duplicate p90_interactivity 40.0",
        ),
        (
            [
                {"p90_interactivity": 32.0, "out_tok_s_per_gpu": 60.0},
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 70.0},
            ],
            "{path}: out_tok_s_per_gpu must not increase as p90_interactivity rises",
        ),
        (
            [
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 70.0},
                {"p90_interactivity": 32.0, "out_tok_s_per_gpu": 60.0},
            ],
            "{path}: out_tok_s_per_gpu must not increase as p90_interactivity rises",
        ),
        (
            [
                {"p90_interactivity": 20.0, "out_tok_s_per_gpu": 100.0},
                {"p90_interactivity": 32.0, "out_tok_s_per_gpu": 60.0},
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 70.0},
            ],
            "{path}: out_tok_s_per_gpu must not increase as p90_interactivity rises",
        ),
    ],
)
def test_load_gpu_reference_rejects_malformed(tmp_path, content, error):
    path = tmp_path / "gpu_ref.json"
    if content is not None:
        path.write_text(content if isinstance(content, str) else json.dumps(content))
    with pytest.raises(ValueError) as exc_info:
        agentx_gate.load_gpu_reference(path)
    assert str(exc_info.value).startswith(error.format(path=path))


def test_load_gpu_reference_accepts_flat_plateau(tmp_path):
    """Equal out_tok_s_per_gpu at rising p90_interactivity is non-increasing."""
    path = tmp_path / "gpu_ref_flat.json"
    path.write_text(
        json.dumps(
            [
                {"p90_interactivity": 32.0, "out_tok_s_per_gpu": 60.0},
                {"p90_interactivity": 40.0, "out_tok_s_per_gpu": 60.0},
            ]
        )
    )
    curve = agentx_gate.load_gpu_reference(path)
    assert curve == [
        agentx_gate.GpuReferencePoint(32.0, 60.0),
        agentx_gate.GpuReferencePoint(40.0, 60.0),
    ]


def test_load_agentx_results_reads_ms_interactivity_from_bench_metrics(tmp_path):
    _write_aiperf_export(
        tmp_path, conc=4, output_tput=352.0, itl_p90_ms=25.0, unit="ms"
    )
    points = agentx_gate.load_agentx_results(tmp_path)
    assert len(points) == 1
    assert points[0].p90_interactivity == pytest.approx(40.0, rel=1e-9)


@pytest.mark.parametrize(
    ("metric_block", "error"),
    [
        ({"p90": 25.0}, "inter_token_latency requires unit 'ms', got None"),
        ({"p90": 25.0, "unit": ""}, "inter_token_latency requires unit 'ms', got ''"),
        (
            {"p90": 25.0, "unit": "MS"},
            "inter_token_latency requires unit 'ms', got 'MS'",
        ),
        (
            {"p90": 0.025, "unit": "s"},
            "inter_token_latency requires unit 'ms', got 's'",
        ),
        (
            {"p90": 25000.0, "unit": "us"},
            "inter_token_latency requires unit 'ms', got 'us'",
        ),
        (
            {"p90": 25.0, "unit": "minutes"},
            "inter_token_latency requires unit 'ms', got 'minutes'",
        ),
    ],
)
def test_load_agentx_results_rejects_missing_or_non_ms_unit(
    tmp_path, metric_block, error
):
    out_dir = tmp_path / "conc_4" / "aiperf_artifacts"
    out_dir.mkdir(parents=True)
    payload = {
        "output_token_throughput": {"unit": "tokens/sec", "avg": 352.0},
        "inter_token_latency": metric_block,
        "request_count": {"unit": "requests", "avg": 100.0},
    }
    (out_dir / "profile_export_aiperf.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=error):
        agentx_gate.load_agentx_results(tmp_path)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"p90_tpot_ms": 25.0}, id="missing_throughput"),
        pytest.param(
            {"output_throughput": -1.0, "p90_tpot_ms": 25.0}, id="negative_throughput"
        ),
        pytest.param({"output_throughput": 352.0}, id="missing_interactivity"),
        pytest.param(
            {"output_throughput": 352.0, "p90_interactivity": 0.0},
            id="zero_interactivity",
        ),
    ],
)
def test_cli_perf_agentx_clean_result_with_bad_metrics_exits_2(
    tmp_path, monkeypatch, capsys, payload
):
    # With no HARD_TIMEOUT and no cancellation the point cannot be read as 0.0.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_c4.json").write_text(json.dumps(payload))
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    ret = _run_cli(
        monkeypatch,
        "--mode", "perf", "--results-dir", str(run_dir),
        "--agentx-gpu-reference", str(ref_file), "--chips", "8",
    )  # fmt: skip
    assert ret == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"ERROR: {run_dir / 'run_c4.json'}: AgentX result requires non-negative "
        "output throughput and positive P90 interactivity\n"
    )


def test_load_agentx_results_edge_cases(tmp_path, capsys):
    # 1) Top-level-only aggregate matching & c0 / leading-zero rejection.
    agg_dir = tmp_path / "agg_scope"
    _write_agentx_aggregate(agg_dir, "agentx", conc=4, output_tput=320.0, p90_intvty=40)
    # Nested aggregate must be ignored; c0 and c01 must be ignored.
    _write_agentx_aggregate(
        agg_dir / "nested", "agentx", conc=8, output_tput=320.0, p90_intvty=40
    )
    (agg_dir / "agentx_c0.json").write_text(
        json.dumps({"output_throughput": 320.0, "p90_interactivity": 40.0})
    )
    (agg_dir / "agentx_c01.json").write_text(
        json.dumps({"output_throughput": 320.0, "p90_interactivity": 40.0})
    )
    points = agentx_gate.load_agentx_results(agg_dir)
    assert [p.key for p in points] == ["agentx_c4"]

    # 3) Malformed JSON without HARD_TIMEOUT raises ValueError.
    bad_dir = tmp_path / "bad_json"
    bad_dir.mkdir()
    (bad_dir / "agentx_c4.json").write_text("{truncated")
    with pytest.raises(ValueError, match="cannot read"):
        agentx_gate.load_agentx_results(bad_dir)

    # 4) Truncated/empty JSON WITH HARD_TIMEOUT records HARD_TIMEOUT (not ValueError).
    trunc_export_dir = tmp_path / "trunc_export"
    export_sub = trunc_export_dir / "conc_16" / "aiperf_artifacts"
    export_sub.mkdir(parents=True)
    (trunc_export_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    (export_sub / "profile_export_aiperf.json").write_text("{truncated")
    points = agentx_gate.load_agentx_results(trunc_export_dir)
    assert points == [agentx_gate.AgentxPoint("c16", 16, 0.0, 0.0, "HARD_TIMEOUT")]

    trunc_agg_dir = tmp_path / "trunc_agg"
    trunc_agg_dir.mkdir()
    (trunc_agg_dir / "HARD_TIMEOUT").write_text("")
    (trunc_agg_dir / "agentx_c8.json").write_text("")
    points = agentx_gate.load_agentx_results(trunc_agg_dir)
    assert points == [agentx_gate.AgentxPoint("agentx_c8", 8, 0.0, 0.0, "HARD_TIMEOUT")]

    # 5) Unified precedence: HARD_TIMEOUT beats was_cancelled=true for both shapes.
    both_dir = tmp_path / "both_markers"
    _write_aiperf_export(both_dir, conc=16, output_tput=396.0, itl_p90_ms=25.0)
    export_path = both_dir / "conc_16/aiperf_artifacts/profile_export_aiperf.json"
    payload = json.loads(export_path.read_text())
    payload["was_cancelled"] = True
    export_path.write_text(json.dumps(payload))
    (both_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    assert agentx_gate.load_agentx_results(both_dir)[0].invalid_reason == (
        "HARD_TIMEOUT"
    )
    _write_agentx_aggregate(
        both_dir, "agentx", conc=16, output_tput=396.0, p90_intvty=40
    )
    assert agentx_gate.load_agentx_results(both_dir)[0].invalid_reason == (
        "HARD_TIMEOUT"
    )

    # 6) Per-directory scoping prevents cross-subtree marker bleed.
    scoped_dir = tmp_path / "scoped"
    _write_aiperf_export(
        scoped_dir / "run_a", conc=16, output_tput=396.0, itl_p90_ms=25
    )
    (scoped_dir / "run_a" / "conc_16" / "HARD_TIMEOUT").write_text("")
    _write_aiperf_export(
        scoped_dir / "run_b", conc=16, output_tput=396.0, itl_p90_ms=25
    )
    _write_agentx_aggregate(
        scoped_dir, "top", conc=16, output_tput=396.0, p90_intvty=40.0
    )
    by_key = {p.key: p for p in agentx_gate.load_agentx_results(scoped_dir)}
    assert by_key["run_a/c16"].invalid_reason == "HARD_TIMEOUT"
    assert by_key["run_b/c16"].invalid_reason is None
    assert by_key["top_c16"].invalid_reason is None

    # 7) Symlink escaping results_dir does not read outside exports or inherit timeout.
    outside = tmp_path / "outside"
    outside_sub = outside / "sub"
    outside_sub.mkdir(parents=True)
    (outside / "HARD_TIMEOUT").write_text("")
    (outside_sub / "profile_export_aiperf.json").write_text(
        json.dumps(
            {
                "output_token_throughput": {"unit": "tokens/sec", "avg": 320.0},
                "inter_token_latency": {"unit": "ms", "p90": 25.0},
                "request_count": {"unit": "requests", "avg": 100.0},
            }
        )
    )
    _write_agentx_aggregate(
        outside_sub, "outside", conc=8, output_tput=320.0, p90_intvty=40.0
    )
    sym_root = tmp_path / "sym_root"
    (sym_root / "conc_8").mkdir(parents=True)
    (sym_root / "conc_8" / "link").symlink_to(outside_sub)
    # Symlink escaping results_dir is ignored: conc_8 has no in-tree results
    # and does not read the outside export or inherit the outside HARD_TIMEOUT.
    assert agentx_gate.load_agentx_results(sym_root) == [
        agentx_gate.AgentxPoint("c8", 8, 0.0, 0.0, "no result file")
    ]
    (sym_root / "linked_c8.json").symlink_to(outside_sub / "outside_c8.json")
    linked_points = agentx_gate.load_agentx_results(sym_root)
    assert len(linked_points) == 1
    assert linked_points[0].key == "linked_c8"
    assert linked_points[0].invalid_reason is None

    # 8) Duplicate profile_export_aiperf.json or aggregates in one scope raise.
    dup_dir = tmp_path / "dup_exports"
    _write_aiperf_export(dup_dir, conc=16, output_tput=396.0, itl_p90_ms=25.0)
    rerun_dir = dup_dir / "conc_16" / "rerun"
    rerun_dir.mkdir(parents=True)
    (rerun_dir / "profile_export_aiperf.json").write_text(
        json.dumps(
            {
                "output_token_throughput": {"unit": "tokens/sec", "avg": 100.0},
                "inter_token_latency": {"unit": "ms", "p90": 25.0},
                "was_cancelled": True,
            }
        )
    )
    with pytest.raises(ValueError, match="duplicate AgentX concurrency point 'c16'"):
        agentx_gate.load_agentx_results(dup_dir)

    dup_agg_dir = tmp_path / "dup_aggs"
    _write_agentx_aggregate(dup_agg_dir, "a", conc=8, output_tput=320.0, p90_intvty=40)
    _write_agentx_aggregate(dup_agg_dir, "b", conc=8, output_tput=320.0, p90_intvty=40)
    with pytest.raises(ValueError, match="duplicate AgentX aggregate for point 'c8'"):
        agentx_gate.load_agentx_results(dup_agg_dir)

    # 9) Exports outside conc_<N>/ are skipped consistently with agentx_points /
    # upload_results, and sibling conc_<N>/HARD_TIMEOUT is still reported.
    stray_only_dir = tmp_path / "stray_export_only"
    stray_only_dir.mkdir()
    stray_export = stray_only_dir / "profile_export_aiperf.json"
    stray_export.write_text(
        json.dumps(
            {
                "output_token_throughput": {"unit": "tokens/sec", "avg": 396.0},
                "inter_token_latency": {"unit": "ms", "p90": 25.0},
                "request_count": {"unit": "requests", "avg": 100.0},
                "input_config": {"phases": [{"kind": "profiling", "concurrency": 16}]},
            }
        )
    )
    assert agentx_gate.load_agentx_results(stray_only_dir) == []
    assert capsys.readouterr().err == (
        f"Skipping {stray_export}: not under a conc_<N>/ directory, "
        "so not an AgentX point.\n"
    )

    (stray_only_dir / "conc_16").mkdir()
    (stray_only_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    points = agentx_gate.load_agentx_results(stray_only_dir)
    assert points == [agentx_gate.AgentxPoint("c16", 16, 0.0, 0.0, "HARD_TIMEOUT")]
    assert "not under a conc_<N>/ directory" in capsys.readouterr().err

    # 10) Concurrency comes from the conc_<N>/ folder name, not input_config.
    folder_conc_dir = tmp_path / "folder_conc_wins"
    _write_aiperf_export(
        folder_conc_dir,
        conc=16,
        output_tput=352.0,
        itl_p90_ms=25.0,
        input_config_conc=8,
    )
    points = agentx_gate.load_agentx_results(folder_conc_dir)
    assert len(points) == 1
    assert points[0].key == "c16"
    assert points[0].concurrency == 16

    # 11) Cancelled export under conc_<N>/ carries was_cancelled=true to a
    # clean top-level aggregate.
    cancel_agg_dir = tmp_path / "cancelled_to_aggregate"
    _write_aiperf_export(cancel_agg_dir, conc=4, output_tput=396.0, itl_p90_ms=25.0)
    cancel_export = (
        cancel_agg_dir / "conc_4" / "aiperf_artifacts" / "profile_export_aiperf.json"
    )
    cancel_payload = json.loads(cancel_export.read_text())
    cancel_payload["was_cancelled"] = True
    cancel_export.write_text(json.dumps(cancel_payload))
    _write_agentx_aggregate(
        cancel_agg_dir, "agentx", conc=4, output_tput=396.0, p90_intvty=40.0
    )
    points = agentx_gate.load_agentx_results(cancel_agg_dir)
    assert len(points) == 1
    assert points[0].key == "agentx_c4"
    assert points[0].invalid_reason == "was_cancelled=true"

    # 12) Interrupted export (HARD_TIMEOUT or was_cancelled=true) with missing/null
    # latency unit records invalid_reason instead of raising ValueError.
    for case_name, extra_fields, create_timeout, expected_reason in (
        ("timeout_null_unit", {}, True, "HARD_TIMEOUT"),
        (
            "cancelled_missing_unit",
            {"was_cancelled": True},
            False,
            "was_cancelled=true",
        ),
    ):
        case_dir = tmp_path / case_name
        art_dir = case_dir / "conc_8" / "aiperf_artifacts"
        art_dir.mkdir(parents=True)
        if create_timeout:
            (case_dir / "conc_8" / "HARD_TIMEOUT").write_text("")
        itl_block = {"p90": 0.0, "unit": None} if create_timeout else {"p90": 25.0}
        (art_dir / "profile_export_aiperf.json").write_text(
            json.dumps(
                {
                    "output_token_throughput": {"unit": "tokens/sec", "avg": 120.0},
                    "inter_token_latency": itl_block,
                    **extra_fields,
                }
            )
        )
        points = agentx_gate.load_agentx_results(case_dir)
        assert points == [agentx_gate.AgentxPoint("c8", 8, 120.0, 0.0, expected_reason)]


def test_cli_perf_agentx_aiperf_and_aggregate_gates(tmp_path, monkeypatch, capsys):
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps({"points": _GPU_REF}))

    # 1) profile_export_aiperf.json: itl p90 = 25.0 ms -> intvty = 40.0 -> gpu ref 55.0.
    # Disaggregated 4P + 4D = 8 physical chips; 352.0 / 8 = 44.0 tok/s/chip = 80.00%.
    aiperf_dir = tmp_path / "aiperf_run"
    _write_aiperf_export(aiperf_dir, conc=16, output_tput=352.0, itl_p90_ms=25.0)
    base_argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(aiperf_dir),
        "--roofline-targets",
        str(_ROOFLINE_TARGETS_PATH),
        "--config-name",
        "kimi-k3-tp8-dp4-ep-agentx",
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
    ]
    # Advisory (no --min-gpu-ratio) exits 0.
    assert _run_cli(monkeypatch, *base_argv) == 0
    out = capsys.readouterr().out
    assert "not modeled" in out
    assert "| `c16` | 40.00 | 44.00 | 55.00 | 80.00% | ADVISORY |" in out
    assert out.endswith(_ROOFLINE_PASS)

    # Blocking at 0.80 passes; blocking at 0.85 fails with clear diagnostic.
    assert _run_cli(monkeypatch, *base_argv, "--min-gpu-ratio", "0.80") == 0
    out = capsys.readouterr().out
    assert out.endswith("PASS: all gated metrics within tolerance.\n")
    assert _run_cli(monkeypatch, *base_argv, "--min-gpu-ratio", "0.85") == 1
    err = capsys.readouterr().err
    assert (
        "FAILED: config=kimi-k3-tp8-dp4-ep-agentx point=c16 "
        "metric=out_tok_s_per_chip@p90_interactivity=40.00 "
        "measured=44.00 tok/s/chip (80.00%) "
        "target>=46.75 tok/s/chip (85.00% of 55.00)" in err
    )

    # 2) <label>_c<N>.json wins over conc_<N>/.../profile_export_aiperf.json without
    # duplicating c16, ignores InferenceX's rank-based per_gpu (999999.0), and handles
    # an above-range c1 point alongside an in-range c16 point.
    _write_agentx_aggregate(
        aiperf_dir, "agentx_k3", conc=1, output_tput=160.0, p90_intvty=120.0
    )
    _write_agentx_aggregate(
        aiperf_dir, "agentx_k3", conc=16, output_tput=396.0, p90_intvty=40.0
    )
    assert _run_cli(monkeypatch, *base_argv, "--min-gpu-ratio", "0.85") == 0
    out = capsys.readouterr().out
    assert "| `agentx_k3_c1` | 120.00 | 20.00 | - | - | SKIP (above range) |" in out
    assert "| `agentx_k3_c16` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in out
    assert "`c16`" not in out
    assert out.endswith("PASS: all gated metrics within tolerance.\n")


def test_cli_perf_agentx_only_config_name_and_pass_lines(tmp_path, monkeypatch, capsys):
    """AgentX-only CLI accepts --config-name alone and emits the right PASS line."""
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    run_dir = tmp_path / "agentx_only"
    _write_agentx_aggregate(run_dir, "agentx", conc=4, output_tput=352.0, p90_intvty=40)
    argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(run_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--config-name",
        "custom-agentx-label",
        "--chips",
        "8",
    ]
    assert _run_cli(monkeypatch, *argv) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        "## AgentX GPU reference speed check "
        "(`custom-agentx-label`, 8 physical chips, advisory)" in captured.out
    )
    assert captured.out.endswith(_ROOFLINE_PASS)

    assert _run_cli(monkeypatch, *argv, "--min-gpu-ratio", "0.8") == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        "## AgentX GPU reference speed check "
        "(`custom-agentx-label`, 8 physical chips, min ratio: 80.00%)" in captured.out
    )
    assert captured.out.endswith("PASS: all gated metrics within tolerance.\n")


def test_cli_perf_agentx_below_min_interactivity_clamps_to_lowest_point(
    tmp_path, monkeypatch, capsys
):
    """Below-min interactivity compares against the lowest curve point; above skips."""
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    # Curve is [(32.0, 60.0), (64.0, 40.0)]. At 8 chips and min_ratio 0.8:
    # lowest-point target is 60.0 * 0.8 = 48.0 tok/s/chip (384.0 tok/s total).
    # 1) A below-min point that regressed (40.0 tok/s/chip = 66.67% of 60.0) fails
    # even when another point in the same run is in-range and passing.
    reg_dir = tmp_path / "regressed_below_min"
    _write_agentx_aggregate(reg_dir, "agentx", conc=4, output_tput=396.0, p90_intvty=40)
    _write_agentx_aggregate(
        reg_dir, "agentx", conc=16, output_tput=320.0, p90_intvty=20.0
    )
    argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(reg_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
    ]
    assert _run_cli(monkeypatch, *argv, "--min-gpu-ratio", "0.8") == 1
    captured = capsys.readouterr()
    assert "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in captured.out
    assert (
        "| `agentx_c16` | 20.00 | 40.00 | 60.00 | 66.67% | FAIL (clamped to min) |"
        in captured.out
    )
    assert (
        "FAILED: config=regressed_below_min point=agentx_c16 "
        "metric=out_tok_s_per_chip@p90_interactivity=20.00 "
        "measured=40.00 tok/s/chip (66.67%) "
        "target>=48.00 tok/s/chip (80.00% of 60.00)" in captured.err
    )

    # Advisory mode reports ADVISORY (clamped to min) and exits 0.
    assert _run_cli(monkeypatch, *argv) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        "| `agentx_c16` | 20.00 | 40.00 | 60.00 | 66.67% | ADVISORY (clamped to min) |"
        in captured.out
    )
    assert captured.out.endswith(_ROOFLINE_PASS)

    # 2) A below-min point clearing 80% of the lowest curve point passes, while an
    # above-range point still stays SKIP (above range).
    pass_dir = tmp_path / "passing_below_min"
    _write_agentx_aggregate(
        pass_dir, "agentx", conc=1, output_tput=160.0, p90_intvty=120.0
    )
    _write_agentx_aggregate(
        pass_dir, "agentx", conc=16, output_tput=384.0, p90_intvty=20.0
    )
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(pass_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
            "--min-gpu-ratio",
            "0.8",
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        "| `agentx_c1` | 120.00 | 20.00 | - | - | SKIP (above range) |" in captured.out
    )
    assert (
        "| `agentx_c16` | 20.00 | 48.00 | 60.00 | 80.00% | PASS (clamped to min) |"
        in captured.out
    )
    assert captured.out.endswith("PASS: all gated metrics within tolerance.\n")


def test_cli_perf_agentx_completion_floor_aiperf_and_aggregate(
    tmp_path, monkeypatch, capsys
):
    """Blocking AgentX gate enforces COMPLETION_FLOOR_RATIO (95%) on both formats."""
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))

    def run_agentx(results_dir, *extra):
        ret = _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(results_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
            *extra,
        )
        captured = capsys.readouterr()
        return ret, captured.out, captured.err

    # 1) aiperf export: 94/100 fails even with passing throughput; advisory passes.
    aiperf_dir = tmp_path / "aiperf_completion"
    _write_aiperf_export(
        aiperf_dir,
        conc=16,
        output_tput=396.0,
        itl_p90_ms=25.0,
        request_count=94.0,
        error_request_count=6.0,
    )
    ret, out, err = run_agentx(aiperf_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `c16` | 40.00 | 49.50 | 55.00 | 90.00% | FAIL (incomplete) |" in out
    assert err == (
        "FAILED: config=aiperf_completion point=c16 metric=completed "
        "completed=94/100 (94.00%) target>=95.00%\n"
    )

    ret, out, err = run_agentx(aiperf_dir)
    assert (ret, err) == (0, "")
    assert "| `c16` | 40.00 | 49.50 | 55.00 | 90.00% | ADVISORY |" in out

    # Failing both throughput and completion reports both reasons and both FAILED lines.
    _write_aiperf_export(
        aiperf_dir,
        conc=16,
        output_tput=220.0,
        itl_p90_ms=25.0,
        request_count=94.0,
        error_request_count=6.0,
    )
    ret, out, err = run_agentx(aiperf_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert (
        "| `c16` | 40.00 | 27.50 | 55.00 | 50.00% | FAIL (throughput, incomplete) |"
        in out
    )
    assert "metric=out_tok_s_per_chip@p90_interactivity=40.00" in err
    assert "metric=completed completed=94/100 (94.00%) target>=95.00%" in err

    # 95/100 (95.00%) clears the floor.
    _write_aiperf_export(
        aiperf_dir,
        conc=16,
        output_tput=396.0,
        itl_p90_ms=25.0,
        request_count=95.0,
        error_request_count=5.0,
    )
    ret, out, err = run_agentx(aiperf_dir, "--min-gpu-ratio", "0.8")
    assert (ret, err) == (0, "")
    assert "| `c16` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in out
    assert out.endswith("PASS: all gated metrics within tolerance.\n")

    # Missing request_count fails closed in blocking mode, stays ADVISORY when ungated.
    missing_cnt_dir = tmp_path / "aiperf_missing_count"
    _write_aiperf_export(
        missing_cnt_dir,
        conc=16,
        output_tput=396.0,
        itl_p90_ms=25.0,
        request_count=None,
    )
    ret, out, err = run_agentx(missing_cnt_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `c16` | 40.00 | 49.50 | 55.00 | 90.00% | FAIL (incomplete) |" in out
    assert "metric=completed missing request_count" in err
    ret, out, err = run_agentx(missing_cnt_dir)
    assert (ret, err) == (0, "")
    assert "| `c16` | 40.00 | 49.50 | 55.00 | 90.00% | ADVISORY |" in out

    # 100% errors on aiperf with no throughput/latency fails as incomplete (not exit 2).
    all_err_dir = tmp_path / "aiperf_all_errors"
    art_dir = all_err_dir / "conc_16" / "aiperf_artifacts"
    art_dir.mkdir(parents=True)
    (art_dir / "profile_export_aiperf.json").write_text(
        json.dumps({"error_request_count": {"unit": "requests", "avg": 10.0}})
    )
    ret, out, err = run_agentx(all_err_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `c16` | 0.00 | 0.00 | - | - | FAIL (incomplete) |" in out
    assert err == (
        "FAILED: config=aiperf_all_errors point=c16 metric=completed "
        "completed=0/10 (0.00%) target>=95.00%\n"
    )
    ret, out, err = run_agentx(all_err_dir)
    assert (ret, err) == (0, "")
    assert "| `c16` | 0.00 | 0.00 | - | - | ADVISORY (incomplete) |" in out

    # 2) InferenceX aggregate with request_accounting: warmups do not cause false fails,
    # while 6 error-dropped out of 100 profiled+errored requests fails.
    agg_dir = tmp_path / "agg_completion"
    _write_agentx_aggregate(
        agg_dir,
        "agentx",
        conc=4,
        output_tput=396.0,
        p90_intvty=40.0,
        num_requests_successful=94,
        error_dropped=6,
        warmup_dropped=40,
    )
    ret, out, err = run_agentx(agg_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | FAIL (incomplete) |" in out
    assert "metric=completed completed=94/100 (94.00%) target>=95.00%" in err

    _write_agentx_aggregate(
        agg_dir,
        "agentx",
        conc=4,
        output_tput=396.0,
        p90_intvty=40.0,
        num_requests_successful=95,
        error_dropped=5,
        warmup_dropped=40,
    )
    ret, out, err = run_agentx(agg_dir, "--min-gpu-ratio", "0.8")
    assert (ret, err) == (0, "")
    assert "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in out

    # Clean aggregate with zero successful requests and no throughput/intvty metrics
    # reports FAIL (incomplete) in blocking mode (not exit 2) and ADVISORY (incomplete)
    # when ungated.
    zero_agg_dir = tmp_path / "agg_zero_success_no_metrics"
    zero_agg_dir.mkdir()
    (zero_agg_dir / "agentx_c4.json").write_text(
        json.dumps(
            {
                "conc": 4,
                "num_requests_total": 10,
                "num_requests_successful": 0,
                "request_accounting": {
                    "records_total": 10,
                    "records_profiled": 0,
                    "records_error_dropped": 10,
                },
            }
        )
    )
    ret, out, err = run_agentx(zero_agg_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `agentx_c4` | 0.00 | 0.00 | - | - | FAIL (incomplete) |" in out
    assert err == (
        "FAILED: config=agg_zero_success_no_metrics point=agentx_c4 "
        "metric=completed completed=0/10 (0.00%) target>=95.00%\n"
    )
    ret, out, err = run_agentx(zero_agg_dir)
    assert (ret, err) == (0, "")
    assert "| `agentx_c4` | 0.00 | 0.00 | - | - | ADVISORY (incomplete) |" in out

    # 3) InferenceX aggregate without request_accounting fails closed even if
    # num_requests_total or num_requests_failed is present.
    no_acct_dir = tmp_path / "agg_without_request_accounting"
    no_acct_dir.mkdir()
    for extra_counts in (
        {"num_requests_successful": 100, "num_requests_total": 100},
        {"num_requests_successful": 100, "num_requests_failed": 0},
        {"num_requests_successful": 48},
    ):
        (no_acct_dir / "agentx_c4.json").write_text(
            json.dumps(
                {
                    "output_throughput": 396.0,
                    "p90_interactivity": 40.0,
                    **extra_counts,
                }
            )
        )
        ret, out, err = run_agentx(no_acct_dir, "--min-gpu-ratio", "0.8")
        assert ret == 1
        assert (
            "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | FAIL (incomplete) |"
            in out
        )
        assert "metric=completed missing request_accounting" in err
        ret, out, err = run_agentx(no_acct_dir)
        assert (ret, err) == (0, "")
        assert "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | ADVISORY |" in out

    # 4) Paired export's completion failure propagates to a paired aggregate, and an
    # above-range point with low completion fails instead of being skipped.
    paired_dir = tmp_path / "paired_completion"
    _write_aiperf_export(
        paired_dir,
        conc=4,
        output_tput=396.0,
        itl_p90_ms=25.0,
        request_count=80.0,
        error_request_count=20.0,
    )
    _write_agentx_aggregate(
        paired_dir, "agentx", conc=4, output_tput=396.0, p90_intvty=40.0
    )
    ret, _, err = run_agentx(paired_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "point=agentx_c4 metric=completed completed=80/100 (80.00%)" in err

    above_incomplete_dir = tmp_path / "above_range_incomplete"
    _write_agentx_aggregate(
        above_incomplete_dir,
        "agentx",
        conc=1,
        output_tput=160.0,
        p90_intvty=120.0,
        num_requests_successful=2,
        error_dropped=98,
    )
    ret, out, err = run_agentx(above_incomplete_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "| `agentx_c1` | 120.00 | 20.00 | - | - | FAIL (incomplete) |" in out
    assert "completed=2/100 (2.00%) target>=95.00%" in err

    # 5) completed_request_count on aiperf, records_profiled fallback on aggregate,
    # and combined clamped-to-min + incomplete labels.
    comp_cnt_dir = tmp_path / "aiperf_completed_request_count"
    art_dir = comp_cnt_dir / "conc_8" / "aiperf_artifacts"
    art_dir.mkdir(parents=True)
    (art_dir / "profile_export_aiperf.json").write_text(
        json.dumps(
            {
                "output_token_throughput": {"unit": "tokens/sec", "avg": 396.0},
                "inter_token_latency": {"unit": "ms", "p90": 25.0},
                "request_count": {"unit": "requests", "avg": 94.0},
                "completed_request_count": {"unit": "requests", "avg": 100.0},
            }
        )
    )
    ret, _, err = run_agentx(comp_cnt_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert "completed=94/100 (94.00%) target>=95.00%" in err

    profiled_dir = tmp_path / "agg_records_profiled_fallback"
    profiled_dir.mkdir()
    (profiled_dir / "agentx_c4.json").write_text(
        json.dumps(
            {
                "output_throughput": 396.0,
                "p90_interactivity": 40.0,
                "request_accounting": {
                    "records_profiled": 100,
                    "records_error_dropped": 0,
                },
            }
        )
    )
    ret, out, err = run_agentx(profiled_dir, "--min-gpu-ratio", "0.8")
    assert (ret, err) == (0, "")
    assert "| `agentx_c4` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in out

    clamped_inc_dir = tmp_path / "clamped_incomplete"
    _write_agentx_aggregate(
        clamped_inc_dir,
        "agentx",
        conc=16,
        output_tput=320.0,
        p90_intvty=20.0,
        num_requests_successful=90,
        error_dropped=10,
    )
    ret, out, err = run_agentx(clamped_inc_dir, "--min-gpu-ratio", "0.8")
    assert ret == 1
    assert (
        "| `agentx_c16` | 20.00 | 40.00 | 60.00 | 66.67% | "
        "FAIL (throughput, incomplete, clamped to min) |" in out
    )
    assert "metric=out_tok_s_per_chip@p90_interactivity=20.00" in err
    assert "metric=completed completed=90/100 (90.00%) target>=95.00%" in err


@pytest.mark.parametrize(
    ("is_aiperf", "extra_fields", "expected_detail"),
    [
        pytest.param(
            True,
            {"request_count": {"unit": "requests", "avg": -1.0}},
            "invalid request_count",
            id="aiperf_invalid_request_count",
        ),
        pytest.param(
            True,
            {
                "request_count": {"unit": "requests", "avg": 100.0},
                "error_request_count": {"unit": "requests", "avg": "bad"},
            },
            "invalid error_request_count",
            id="aiperf_invalid_error_request_count",
        ),
        pytest.param(
            True,
            {
                "request_count": {"unit": "requests", "avg": 100.0},
                "completed_request_count": {"unit": "requests", "avg": True},
            },
            "invalid completed_request_count",
            id="aiperf_invalid_completed_request_count",
        ),
        pytest.param(
            False,
            {"request_accounting": "not-a-dict"},
            "invalid request_accounting ('not-a-dict')",
            id="agg_invalid_request_accounting",
        ),
        pytest.param(
            False,
            {
                "num_requests_successful": -1,
                "request_accounting": {"records_error_dropped": 0},
            },
            "invalid num_requests_successful (-1)",
            id="agg_invalid_num_requests_successful",
        ),
        pytest.param(
            False,
            {
                "request_accounting": {
                    "records_profiled": "bad",
                    "records_error_dropped": 0,
                }
            },
            "invalid num_requests_successful ('bad')",
            id="agg_invalid_records_profiled",
        ),
        pytest.param(
            False,
            {
                "request_accounting": {
                    "records_profiled": 94,
                    "records_error_dropped": 6,
                }
            },
            "completed=94/100 (94.00%) target>=95.00%",
            id="agg_records_profiled_below_floor",
        ),
        pytest.param(
            False,
            {
                "num_requests_successful": 100,
                "request_accounting": {"records_profiled": 100},
            },
            "missing request_accounting.records_error_dropped",
            id="agg_missing_records_error_dropped",
        ),
        pytest.param(
            False,
            {
                "num_requests_successful": 100,
                "request_accounting": {"records_error_dropped": -2},
            },
            "invalid records_error_dropped (-2)",
            id="agg_invalid_records_error_dropped",
        ),
    ],
)
def test_cli_perf_agentx_invalid_completion_counts_fail_closed(
    tmp_path, monkeypatch, capsys, is_aiperf, extra_fields, expected_detail
):
    """Every invalid completion-count branch fails closed with metric=completed."""
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    run_dir = tmp_path / "invalid_counts"
    if is_aiperf:
        art_dir = run_dir / "conc_8" / "aiperf_artifacts"
        art_dir.mkdir(parents=True)
        payload = {
            "output_token_throughput": {"unit": "tokens/sec", "avg": 396.0},
            "inter_token_latency": {"unit": "ms", "p90": 25.0},
            **extra_fields,
        }
        (art_dir / "profile_export_aiperf.json").write_text(json.dumps(payload))
        point_key = "c8"
    else:
        run_dir.mkdir()
        payload = {
            "output_throughput": 396.0,
            "p90_interactivity": 40.0,
            **extra_fields,
        }
        (run_dir / "agentx_c4.json").write_text(json.dumps(payload))
        point_key = "agentx_c4"

    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        str(run_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
        "--min-gpu-ratio",
        "0.8",
    )
    captured = capsys.readouterr()
    assert ret == 1
    assert (
        f"| `{point_key}` | 40.00 | 49.50 | 55.00 | 90.00% | FAIL (incomplete) |"
        in captured.out
    )
    assert f"point={point_key} metric=completed {expected_detail}" in captured.err


def test_cli_perf_agentx_dot_results_dir_uses_resolved_name(
    tmp_path, monkeypatch, capsys
):
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    run_dir = tmp_path / "my_agentx_run"
    _write_agentx_aggregate(run_dir, "agentx", conc=4, output_tput=352.0, p90_intvty=40)
    monkeypatch.chdir(run_dir)
    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        ".",
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
        "--min-gpu-ratio",
        "0.9",
    )
    assert ret == 1
    captured = capsys.readouterr()
    assert "## AgentX GPU reference speed check (`my_agentx_run`," in captured.out
    assert "FAILED: config=my_agentx_run point=agentx_c4 " in captured.err


def test_cli_perf_agentx_all_out_of_range_and_bad_inputs(tmp_path, monkeypatch, capsys):
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))

    # Zero AgentX files exits 2.
    empty_dir = tmp_path / "empty_agentx"
    empty_dir.mkdir()
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(empty_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
        )
        == 2
    )
    assert "no AgentX result files" in capsys.readouterr().err

    # Every point out of range fails when --min-gpu-ratio is set (no vacuous pass).
    oor_dir = tmp_path / "oor"
    _write_agentx_aggregate(
        oor_dir, "agentx_k3", conc=1, output_tput=160.0, p90_intvty=120.0
    )
    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        str(oor_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
        "--min-gpu-ratio",
        "0.8",
    )
    assert ret == 1
    assert (
        "measured=0 gated points (all above max p90_interactivity=64.00)"
        in capsys.readouterr().err
    )

    # Missing chip count with --agentx-gpu-reference exits 2.
    ret = _run_cli(
        monkeypatch,
        "--mode",
        "perf",
        "--results-dir",
        str(oor_dir),
        "--agentx-gpu-reference",
        str(ref_file),
    )
    assert ret == 2
    assert "--chips is required with --agentx-gpu-reference" in capsys.readouterr().err

    # Flat p90_tpot_ms in <label>_c<N>.json (1000.0 / 25.0 = 40.0) also works.
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    (flat_dir / "run_c4.json").write_text(
        json.dumps(
            {
                "output_throughput": 352.0,
                "p90_tpot_ms": 25.0,
                "num_requests_successful": 100,
                "request_accounting": {"records_error_dropped": 0},
            }
        )
    )
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(flat_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
            "--min-gpu-ratio",
            "0.8",
        )
        == 0
    )
    capsys.readouterr()


def test_cli_perf_agentx_cancelled_and_hard_timeout_fail_gate(
    tmp_path, monkeypatch, capsys
):
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))

    # 1) profile_export_aiperf.json with was_cancelled=true fails --min-gpu-ratio,
    # while submission_valid=false on a clean --fast 1 point is allowed.
    cancelled_dir = tmp_path / "cancelled"
    _write_aiperf_export(cancelled_dir, conc=4, output_tput=396.0, itl_p90_ms=25.0)
    fast_meta = json.loads(
        (
            cancelled_dir / "conc_4/aiperf_artifacts/profile_export_aiperf.json"
        ).read_text()
    )
    fast_meta["metadata"] = {"submission_valid": False}
    (cancelled_dir / "conc_4/aiperf_artifacts/profile_export_aiperf.json").write_text(
        json.dumps(fast_meta)
    )
    _write_aiperf_export(cancelled_dir, conc=16, output_tput=396.0, itl_p90_ms=25.0)
    c16_path = cancelled_dir / "conc_16/aiperf_artifacts/profile_export_aiperf.json"
    c16_data = json.loads(c16_path.read_text())
    c16_data["was_cancelled"] = True
    c16_path.write_text(json.dumps(c16_data))

    argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(cancelled_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
    ]
    assert _run_cli(monkeypatch, *argv) == 0
    assert "ADVISORY (was_cancelled=true)" in capsys.readouterr().out

    assert _run_cli(monkeypatch, *argv, "--min-gpu-ratio", "0.8") == 1
    err = capsys.readouterr().err
    assert "point=c16" in err and "was_cancelled=true" in err
    assert "point=c4" not in err

    # 2) Cancelled export under conc_4/ carries was_cancelled=true onto clean
    # top-level agentx_c4.json with no HARD_TIMEOUT and exits 1.
    cancel_agg_dir = tmp_path / "cancelled_agg"
    _write_aiperf_export(cancel_agg_dir, conc=4, output_tput=396.0, itl_p90_ms=25.0)
    c4_export = cancel_agg_dir / "conc_4/aiperf_artifacts/profile_export_aiperf.json"
    c4_data = json.loads(c4_export.read_text())
    c4_data["was_cancelled"] = True
    c4_export.write_text(json.dumps(c4_data))
    _write_agentx_aggregate(
        cancel_agg_dir, "agentx", conc=4, output_tput=396.0, p90_intvty=40.0
    )
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(cancel_agg_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
            "--min-gpu-ratio",
            "0.8",
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "point=agentx_c4" in err and "was_cancelled=true" in err

    # 3) <label>_c<N>.json with conc_<N>/HARD_TIMEOUT fails --min-gpu-ratio, and
    # a conc_<N>/HARD_TIMEOUT dir with no aggregate is not hidden by a passing c4.
    timeout_dir = tmp_path / "timeout"
    _write_agentx_aggregate(
        timeout_dir, "agentx_k3", conc=4, output_tput=396.0, p90_intvty=40.0
    )
    (timeout_dir / "conc_16").mkdir(parents=True)
    (timeout_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    t_argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(timeout_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
        "--min-gpu-ratio",
        "0.8",
    ]
    assert _run_cli(monkeypatch, *t_argv) == 1
    err = capsys.readouterr().err
    assert "point=c16" in err and "HARD_TIMEOUT" in err

    # Even with truncated JSON after HARD_TIMEOUT, blocking mode exits 1 (not 2).
    (timeout_dir / "agentx_k3_c16.json").write_text("{truncated")
    assert _run_cli(monkeypatch, *t_argv) == 1
    err = capsys.readouterr().err
    assert "point=agentx_k3_c16" in err and "HARD_TIMEOUT" in err

    # 4) HARD_TIMEOUT export with null latency unit exits 1 (not 2).
    null_unit_dir = tmp_path / "null_unit_timeout"
    art_dir = null_unit_dir / "conc_16" / "aiperf_artifacts"
    art_dir.mkdir(parents=True)
    (null_unit_dir / "conc_16" / "HARD_TIMEOUT").write_text("")
    (art_dir / "profile_export_aiperf.json").write_text(
        json.dumps(
            {
                "output_token_throughput": {"unit": "tokens/sec", "avg": 0.0},
                "inter_token_latency": {"p90": 0.0, "unit": None},
            }
        )
    )
    assert (
        _run_cli(
            monkeypatch,
            "--mode",
            "perf",
            "--results-dir",
            str(null_unit_dir),
            "--agentx-gpu-reference",
            str(ref_file),
            "--chips",
            "8",
            "--min-gpu-ratio",
            "0.8",
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "point=c16" in err and "HARD_TIMEOUT" in err

    # 5) A conc_<N>/ directory with no export, aggregate, or HARD_TIMEOUT
    # marker (even if it contains a log file) fails the blocking gate when
    # other points pass.
    missing_dir = tmp_path / "empty_conc_dir"
    _write_agentx_aggregate(
        missing_dir, "agentx_k3", conc=4, output_tput=396.0, p90_intvty=40.0
    )
    (missing_dir / "conc_16").mkdir(parents=True)
    (missing_dir / "conc_16" / "replay.log").write_text("client exited early\n")
    m_argv = [
        "--mode",
        "perf",
        "--results-dir",
        str(missing_dir),
        "--agentx-gpu-reference",
        str(ref_file),
        "--chips",
        "8",
    ]
    assert _run_cli(monkeypatch, *m_argv) == 0
    out = capsys.readouterr().out
    assert "| `c16` | 0.00 | 0.00 | - | - | ADVISORY (no result file) |" in out
    assert out.endswith(_ROOFLINE_PASS)

    assert _run_cli(monkeypatch, *m_argv, "--min-gpu-ratio", "0.8") == 1
    captured = capsys.readouterr()
    assert "| `agentx_k3_c4` | 40.00 | 49.50 | 55.00 | 90.00% | PASS |" in captured.out
    assert "| `c16` | 0.00 | 0.00 | - | - | FAIL (no result file) |" in captured.out
    assert (
        "FAILED: config=empty_conc_dir point=c16 metric=out_tok_s_per_chip "
        "measured=invalid (no result file) target>=80.00% of GPU reference"
        in captured.err
    )


@pytest.mark.parametrize(
    ("base_tput", "roof_ratio", "gpu_ratio", "expected_rc", "expected_err_fragments"),
    [
        pytest.param(3200.0, "0.8", "0.8", 0, [], id="all_pass"),
        pytest.param(
            4000.0, "0.8", "0.8", 1, ["metric(s) regressed"], id="baseline_only_fails"
        ),
        pytest.param(
            3200.0,
            "0.9",
            "0.8",
            1,
            ["cell=isl1024_osl1024_c1"],
            id="roofline_only_fails",
        ),
        pytest.param(3200.0, "0.8", "0.9", 1, ["point=agentx_c4"], id="gpu_only_fails"),
        pytest.param(
            4000.0,
            "0.9",
            "0.9",
            1,
            ["metric(s) regressed", "cell=isl1024_osl1024_c1", "point=agentx_c4"],
            id="all_three_fail",
        ),
    ],
)
def test_cli_perf_combined_baseline_roofline_and_gpu_gates(
    roofline_run,
    tmp_path,
    base_tput,
    roof_ratio,
    gpu_ratio,
    expected_rc,
    expected_err_fragments,
):
    results_dir = tmp_path / "results"
    # 4 chips: roofline cell is 3200/4 = 800 (80% of 1000); AgentX is 176/4 = 44
    # at p90_intvty=40 (80% of GPU ref 55.0).
    _write_agentx_aggregate(
        results_dir, "agentx", conc=4, output_tput=176.0, p90_intvty=40.0
    )
    baseline_file = tmp_path / "perf.baseline.json"
    baseline_file.write_text(
        json.dumps({"isl1024_osl1024_c1": {"output_token_throughput": base_tput}})
    )
    # The other gated cfg cell, at 100% of its roofline and outside the baseline.
    _write_perf_cell(results_dir, "isl1024_osl1024_c8", output_throughput=2000.0)
    ref_file = tmp_path / "gpu_ref.json"
    ref_file.write_text(json.dumps(_GPU_REF))
    ret, out, err = roofline_run(
        "cfg",
        "--baseline",
        str(baseline_file),
        "--chips",
        "4",
        "--min-roofline-ratio",
        roof_ratio,
        "--agentx-gpu-reference",
        str(ref_file),
        "--min-gpu-ratio",
        gpu_ratio,
    )
    assert ret == expected_rc
    assert "## Perf regression check" in out
    assert "## Roofline speed check" in out
    assert "## AgentX GPU reference speed check" in out
    for fragment in expected_err_fragments:
        assert fragment in err
    if expected_rc == 0:
        assert err == ""
        assert out.endswith("PASS: all gated metrics within tolerance.\n")
