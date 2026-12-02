# SPDX-License-Identifier: Apache-2.0
"""Publish audited DSV4.1 throughput to the step's native GitHub check."""

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts/dsv41_bench/server_steps")
)
from sweep.prefill_metrics import middle_chunk_estimate  # noqa: E402


def fixed_decode_metric(report: dict) -> dict:
    metric = report["decode_throughput"]
    if (
        metric["basis"] != "fixed_accepted_tokens_median_step_estimate"
        or metric["accepted_tokens_per_request_step"] != 3.47
    ):
        raise ValueError("Decode primary metric must use fixed 3.47 accepted tokens")
    return metric


def short_batch_ms(sample: dict, output: Path, index: int, case: str) -> float:
    if "host_batch_ms" in sample:
        return sample["host_batch_ms"]
    # Older short-prompt reports only saved packing and raw worker timestamps.
    from bench_cached_extend import (
        SCENARIO,
        case_scenario,
        rank_results,
        summarize_prefill,
    )

    raw = json.loads((output / f"round-{index}-steps.json").read_text())
    replay = summarize_prefill(
        rank_results(raw["results"]), case_scenario(SCENARIO, case)
    )
    return replay["host_batch_ms"]


def render_summary(root: Path, commit: str) -> str:
    """Render complete formal results from this commit; reject partial artifacts."""
    timing = json.loads((root / "startup.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    fixed = json.loads((root / "fixed/manifest.json").read_text())
    if not timing["completed"] or timing["formal_status"] != "passed":
        raise ValueError("Formal benchmark did not complete successfully")
    if manifest["identity"]["torchtpu"]["commit"] != commit:
        raise ValueError("Benchmark artifacts do not match the CI commit")
    rounds = fixed["rounds"]
    if rounds < 1:
        raise ValueError("No formal rounds were recorded")
    reports = [
        json.loads((root / "fixed" / f"round-{i}-summary.json").read_text())
        for i in range(1, rounds + 1)
    ]
    scenario = fixed["scenario"]
    if scenario["dp_size"] == 16:
        audit = json.loads((root / "multihost-audit.json").read_text())
        if (
            not audit["completed"]
            or audit["commit"] != commit
            or audit["rounds"] != rounds
            or audit["ranks"] != list(range(16))
            or len(set(audit["hosts"])) != 2
        ):
            raise ValueError("DP16 requires a complete two-host audit")
    if any(r["warmup"] or r["scenario"] != scenario for r in reports):
        raise ValueError("Expected formal rounds from one benchmark scenario")
    if scenario["name"] == "decode":
        metrics = [
            (
                "**Decode (median step, fixed 3.47)**",
                [fixed_decode_metric(r) for r in reports],
            ),
            ("Decode (observed window)", [r["categories"]["decode"] for r in reports]),
        ]
        median_step_ms = statistics.median(
            r["categories"]["decode"]["median_step_ms"] for r in reports
        )
        detail = (
            "Primary estimate uses fixed 3.47 accepted tokens/request/step. "
            f"Median step: {median_step_ms:.3f} ms. "
            "Observed window counts actual accepted output tokens, including bonus. "
            "The fixed estimate is not measured output throughput."
        )
    elif scenario["name"] == "encoder_extend":
        step, global_rate = middle_chunk_estimate(reports)
        metrics = [
            (
                "**Prefill (middle chunks)**",
                [
                    {
                        "global_tokens_s": global_rate,
                        "per_physical_chip_tokens_s": global_rate
                        / scenario["physical_chips"],
                    }
                ],
            )
        ]
        detail = (
            f"Middle chunk: {step:.3f} ms/chunk (host cadence). "
            "Rates are estimates for new input tokens."
        )
    else:
        raise ValueError(f"Unsupported scenario: {scenario['name']}")
    lines = [
        "| Metric | tokens/s (global) | tokens/s/chip |",
        "| --- | ---: | ---: |",
    ]
    for label, values in metrics:
        rates = [
            statistics.median(v[key] for v in values)
            for key in ("global_tokens_s", "per_physical_chip_tokens_s")
        ]
        if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
            raise ValueError("Throughput must be finite and positive")
        lines.append(f"| {label} | {rates[0]:,.2f} | {rates[1]:,.2f} |")
    seconds = (timing["finished_wall_ns"] - timing["launch_wall_ns"]) / 1e9
    if seconds <= 0:
        raise ValueError("Benchmark duration must be positive")
    lines += [
        "",
        f"**Benchmark duration: {seconds / 60:.2f} min** "
        "(server launch through shutdown, including startup and warmup; "
        "excludes CI queue, image setup and input preparation).",
        "",
        f"Median across {rounds} formal round(s). {detail}",
        f"DP{scenario['dp_size']}, C{scenario['concurrency']}, "
        f"{scenario['physical_chips']} physical chips. "
        f"Profile: {timing['profile_status']}.",
    ]
    for directory, case in manifest.get("cases", {}).items():
        if case is None:
            continue
        output = root / directory
        client = json.loads((output / "manifest.json").read_text())
        if client["case"] != case or client["rounds"] < 1:
            raise ValueError(f"Invalid benchmark case: {directory}")
        if (
            scenario["dp_size"] == 16
            and audit["case_rounds"][directory] != client["rounds"]
        ):
            raise ValueError(f"Missing audited rounds for {directory}")
        samples = [
            json.loads((output / f"round-{i}-summary.json").read_text())
            for i in range(1, client["rounds"] + 1)
        ]
        if scenario["name"] == "decode":
            step = statistics.median(
                s["categories"]["decode"]["median_step_ms"] for s in samples
            )
            rate = statistics.median(
                fixed_decode_metric(s)["per_physical_chip_tokens_s"] for s in samples
            )
            result = f"{step:.3f} ms/step, {rate:,.0f} tok/s/chip (fixed 3.47)"
        elif client["scenario"]["prefix_tokens"]:
            step, global_rate = middle_chunk_estimate(samples)
            rate = global_rate / scenario["physical_chips"]
            result = (
                f"{step:.3f} ms/middle chunk (host), "
                f"{rate:,.0f} estimated new tok/s/chip"
            )
        else:
            step = statistics.median(
                short_batch_ms(sample, output, i, case)
                for i, sample in enumerate(samples, 1)
            )
            result = f"{step:.3f} ms/batch (host, all prefill steps)"
        seconds = json.loads((output / "client-timing.json").read_text())["seconds"]
        lines.append(f"- {case}: {result} ({seconds:.0f} s client wall time)")
    return "\n".join(lines)


def main() -> None:
    """Update the native check and keep a copy in the job artifacts."""
    root = Path(sys.argv[1])
    command_status = int(sys.argv[2])
    commit, job_url = sys.argv[3:5]
    report_status = 0
    if command_status:
        summary = (
            f"**No valid throughput result.** Benchmark command failed "
            f"(exit {command_status}). Partial measurements are not published."
        )
    else:
        try:
            summary = render_summary(root, commit)
        except (OSError, ValueError, KeyError, TypeError) as error:
            summary = (
                f"**No valid throughput result.** Cannot read audited results: {error}"
            )
            report_status = 1
    summary += f"\n\nCommit: `{commit}` · [Buildkite job and artifacts]({job_url})\n"
    root.mkdir(parents=True, exist_ok=True)
    (root / "github-check-summary.md").write_text(summary)
    print(summary)
    subprocess.run(
        ["buildkite-agent", "step", "update", "notify.github_check.output.summary"],
        input=summary,
        text=True,
        check=True,
    )
    sys.exit(report_status)


if __name__ == "__main__":
    main()
