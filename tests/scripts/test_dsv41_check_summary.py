# SPDX-License-Identifier: Apache-2.0
"""CPU checks for GitHub-visible throughput and failure reporting."""

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "dsv41_check_summary", _REPO / ".buildkite/scripts/dsv41_check_summary.py"
)
assert _SPEC is not None and _SPEC.loader is not None
summary = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(summary)
pytestmark = pytest.mark.cpu_test


def write_result(root, scenario, dp_size=8):
    """Use skewed rounds to distinguish median from mean aggregation."""
    (root / "fixed").mkdir(parents=True)
    timing = dict(
        completed=True,
        formal_status="passed",
        profile_status="disabled",
        launch_wall_ns=0,
        finished_wall_ns=120_000_000_000,
    )
    (root / "startup.json").write_text(json.dumps(timing))
    (root / "manifest.json").write_text(
        json.dumps({"identity": {"torchtpu": {"commit": "abc"}}})
    )
    spec = dict(
        name=scenario,
        dp_size=dp_size,
        concurrency=48 * dp_size,
        physical_chips=dp_size // 2,
    )
    if dp_size == 16:
        (root / "multihost-audit.json").write_text(
            json.dumps(
                {
                    "completed": True,
                    "commit": "abc",
                    "rounds": 3,
                    "hosts": ["head", "worker"],
                    "ranks": list(range(16)),
                }
            )
        )
    (root / "fixed/manifest.json").write_text(
        json.dumps({"rounds": 3, "scenario": spec})
    )
    for i, rate in enumerate([400, 800, 8000], 1):
        metric = dict(
            global_tokens_s=rate,
            per_physical_chip_tokens_s=rate / spec["physical_chips"],
        )
        report = dict(
            warmup=False,
            scenario=spec,
            decode_throughput={
                "basis": "fixed_accepted_tokens_median_step_estimate",
                "accepted_tokens_per_request_step": 3.47,
                **metric,
            },
            categories={
                "encoder_middle": {
                    "effective_tokens": 1600,
                    "steps": 2,
                    "median_step_ms": 800_000 / rate,
                },
                "decode": dict(
                    global_tokens_s=200,
                    per_physical_chip_tokens_s=200 / spec["physical_chips"],
                    median_step_ms=384 * 3.47 / rate * 1000,
                ),
            },
        )
        (root / f"fixed/round-{i}-summary.json").write_text(json.dumps(report))


@pytest.mark.parametrize("scenario", ["decode", "encoder_extend"])
def test_formal_median_and_duration_are_visible(tmp_path, scenario):
    write_result(tmp_path, scenario)
    text = summary.render_summary(tmp_path, "abc")
    assert "| 800.00 | 200.00 |" in text
    assert "2.00 min" in text and "3 formal round(s)" in text
    if scenario == "decode":
        assert "Decode (median step, fixed 3.47)" in text
        assert "fixed 3.47 accepted tokens/request/step" in text
        assert "Median step: 1665.600 ms" in text
        assert "not measured output throughput" in text
        assert "Decode (observed window) | 200.00 | 50.00" in text
    else:
        assert "Prefill (middle chunks)" in text


@pytest.mark.parametrize(
    "invalid", ["missing_round", "wrong_commit", "failed", "warmup"]
)
def test_unverified_results_are_rejected(tmp_path, invalid):
    write_result(tmp_path, "decode")
    commit = "wrong" if invalid == "wrong_commit" else "abc"
    if invalid == "missing_round":
        (tmp_path / "fixed/round-2-summary.json").unlink()
    elif invalid in ("failed", "warmup"):
        path = tmp_path / (
            "startup.json" if invalid == "failed" else "fixed/round-1-summary.json"
        )
        data = json.loads(path.read_text())
        data["formal_status" if invalid == "failed" else "warmup"] = (
            "failed" if invalid == "failed" else True
        )
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        summary.render_summary(tmp_path, commit)


@pytest.mark.parametrize("invalid", ["legacy_basis", "wrong_fixed_tokens"])
def test_decode_check_rejects_other_accounting_policies(tmp_path, invalid):
    write_result(tmp_path, "decode")
    path = tmp_path / "fixed/round-1-summary.json"
    report = json.loads(path.read_text())
    if invalid == "legacy_basis":
        report["decode_throughput"]["basis"] = "median_step_estimate"
    else:
        report["decode_throughput"]["accepted_tokens_per_request_step"] = 4.0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="fixed 3.47"):
        summary.render_summary(tmp_path, "abc")


def _publish(tmp_path, command_status, agent_status):
    """Run dsv41_publish_check.sh around a stub benchmark and buildkite-agent."""
    root = tmp_path / "perf_eval_results/dsv41/benchmark"
    write_result(root, "decode", dp_size=16)
    agent = tmp_path / "bin/buildkite-agent"
    agent.parent.mkdir()
    agent.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > agent-args\ncat > published.md\n'
        f"exit {agent_status}\n"
    )
    agent.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{agent.parent}:{os.environ['PATH']}",
        "BUILDKITE_COMMIT": "abc",
        "BUILDKITE_BUILD_URL": "https://buildkite.com/test/1",
        "BUILDKITE_JOB_ID": "job",
    }
    return subprocess.run(
        [
            "bash",
            str(_REPO / ".buildkite/scripts/dsv41_publish_check.sh"),
            str(root),
            "sh",
            "-c",
            f"touch ran; exit {command_status}",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "command_status,agent_status", [(0, 0), (37, 0), (37, 9), (0, 9)]
)
def test_pod_publisher_preserves_command_failure(
    tmp_path, command_status, agent_status
):
    result = _publish(tmp_path, command_status, agent_status)
    assert result.returncode == (command_status or (1 if agent_status else 0)), (
        result.stdout + result.stderr
    )
    assert (tmp_path / "ran").exists()
    published = (tmp_path / "published.md").read_text()
    assert "notify.github_check.output.summary" in (tmp_path / "agent-args").read_text()
    assert "Commit: `abc`" in published
    assert "https://buildkite.com/test/1#job" in published
    if command_status:
        assert "exit 37" in published and "tokens/s" not in published
    else:
        assert "800.00" in published
    # The pod uploads the copy under ARTIFACTS_DIR with the rest.
    copy = tmp_path / "perf_eval_results/dsv41/benchmark/github-check-summary.md"
    assert copy.read_text() == published


def test_pod_publisher_requires_a_command(tmp_path):
    result = subprocess.run(
        ["bash", str(_REPO / ".buildkite/scripts/dsv41_publish_check.sh"), "x"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == 2


@pytest.mark.parametrize("invalid", ["missing", "failed", "wrong_commit", "partial"])
def test_dp16_requires_both_host_audits(tmp_path, invalid):
    write_result(tmp_path, "decode", dp_size=16)
    path = tmp_path / "multihost-audit.json"
    data = json.loads(path.read_text())
    if invalid == "missing":
        path.unlink()
    else:
        if invalid == "failed":
            data["completed"] = False
        elif invalid == "wrong_commit":
            data["commit"] = "old"
        else:
            data["ranks"] = list(range(8))
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        summary.render_summary(tmp_path, "abc")


def test_dp16_check_reports_eight_physical_chips(tmp_path):
    write_result(tmp_path, "decode", dp_size=16)
    rendered = summary.render_summary(tmp_path, "abc")
    assert "| 800.00 | 100.00 |" in rendered
    assert "DP16, C768, 8 physical chips" in rendered


def test_decode_check_requires_audited_sweep_case(tmp_path):
    write_result(tmp_path, "decode", 16)
    root = tmp_path
    case = "mix-47plus1-600k"
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["cases"] = {"fixed": None, case: case}
    (root / "manifest.json").write_text(json.dumps(manifest))
    output = root / case
    output.mkdir()
    (output / "manifest.json").write_text(json.dumps({"case": case, "rounds": 1}))
    (output / "round-1-summary.json").write_text(
        json.dumps(
            {
                "decode_throughput": {
                    "basis": "fixed_accepted_tokens_median_step_estimate",
                    "accepted_tokens_per_request_step": 3.47,
                    "per_physical_chip_tokens_s": 12337.78,
                },
                "categories": {
                    "decode": {
                        "median_step_ms": 27,
                        "per_physical_chip_tokens_s": 14000,
                    }
                },
            }
        )
    )
    (output / "client-timing.json").write_text(json.dumps({"seconds": 240}))
    path = root / "multihost-audit.json"
    audit = json.loads(path.read_text())
    audit["case_rounds"] = {case: 1}
    path.write_text(json.dumps(audit))
    assert (
        f"{case}: 27.000 ms/step, 12,338 tok/s/chip (fixed 3.47)"
        in summary.render_summary(root, "abc")
    )
    audit["case_rounds"][case] = 0
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="Missing audited rounds"):
        summary.render_summary(root, "abc")


def test_prefill_sweep_reports_host_times(tmp_path):
    write_result(tmp_path, "encoder_extend")
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["cases"] = {"01-long": "p300k-6k", "02-short": "p128-c128"}
    path.write_text(json.dumps(manifest))
    for directory, case in manifest["cases"].items():
        out = tmp_path / directory
        out.mkdir()
        prefix = 307200 if case == "p300k-6k" else 0
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "rounds": 1,
                    "case": case,
                    "scenario": {"prefix_tokens": prefix},
                }
            )
        )
        (out / "client-timing.json").write_text('{"seconds": 30}')
        report = (
            {"host_batch_ms": 225.75}
            if prefix == 0
            else {
                "categories": {
                    "encoder_middle": {
                        "median_step_ms": 50,
                        "effective_tokens": 32704,
                        "steps": 2,
                        "per_physical_chip_tokens_s": 1,
                    }
                },
            }
        )
        (out / "round-1-summary.json").write_text(json.dumps(report))
    text = summary.render_summary(tmp_path, "abc")
    assert (
        "p300k-6k: 50.000 ms/middle chunk (host), 81,760 estimated new tok/s/chip"
        in text
    )
    assert "p128-c128: 225.750 ms/batch (host, all prefill steps)" in text
