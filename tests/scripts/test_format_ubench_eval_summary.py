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
"""Unit tests for scripts/vllm/benchmarking/format_ubench_eval_summary.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
from typing import Any

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = (
    _REPO_ROOT / "scripts" / "vllm" / "benchmarking" / "format_ubench_eval_summary.py"
)
_GOLDEN_PATH = (
    pathlib.Path(__file__).resolve().parent
    / "data"
    / "ubench_eval"
    / "public_eval_summary_golden.json"
)
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "ubench-eval.yml"

_existing = sys.modules.get("format_ubench_eval_summary")
if (
    _existing is not None
    and getattr(_existing, "__file__", None) is not None
    and pathlib.Path(_existing.__file__).resolve() == _SCRIPT_PATH.resolve()
):
    formatter = _existing
else:
    _spec = importlib.util.spec_from_file_location(
        "format_ubench_eval_summary", _SCRIPT_PATH
    )
    assert _spec is not None and _spec.loader is not None
    formatter = importlib.util.module_from_spec(_spec)
    sys.modules["format_ubench_eval_summary"] = formatter
    _spec.loader.exec_module(formatter)


def _load_golden() -> dict[str, Any]:
    return json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))


def _write_json(path: pathlib.Path, payload: Any) -> pathlib.Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_golden_fixture_structure() -> None:
    golden = _load_golden()
    assert golden["schema_version"] == "1.0"
    assert golden["terminal_statuses"] == ["PASS", "FAIL", "NOT_GATED", "ERROR"]
    assert golden["green_statuses"] == ["PASS"]
    assert set(golden["golden_cases"]) == {
        "pass_verdict_only",
        "fail_accuracy",
        "not_gated_speed_only",
        "error_fail_closed",
    }
    assert set(golden["negative_cases"]) == {
        "unknown_schema_version",
        "nonempty_scores_must_not_render",
    }


@pytest.mark.parametrize(
    ("case_name", "expected_exit", "expected_overall", "expected_accuracy"),
    [
        ("pass_verdict_only", 0, "PASS", "PASS"),
        ("fail_accuracy", 1, "FAIL", "FAIL"),
        ("not_gated_speed_only", 1, "NOT_GATED", "NOT_GATED"),
        ("error_fail_closed", 1, "ERROR", "ERROR"),
    ],
)
def test_golden_positive_cases(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    expected_exit: int,
    expected_overall: str,
    expected_accuracy: str,
) -> None:
    payload = _load_golden()["golden_cases"][case_name]
    summary_file = _write_json(tmp_path / f"{case_name}.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(summary_file),
            "--step-summary",
            str(step_summary),
        ]
    )

    stdout = capsys.readouterr().out
    written = step_summary.read_text(encoding="utf-8")
    assert rc == expected_exit
    assert stdout == written
    assert f"| Overall | **{expected_overall}** |" in written
    assert f"| Accuracy | {expected_accuracy} |" in written
    assert f"| Speed | {payload['speed_status']} |" in written
    assert f"`{payload['run_id']}`" in written
    assert f"`{payload['config_id']}`" in written
    assert f"`{payload['generated_at']}`" in written

    if case_name == "pass_verdict_only":
        assert "### Links" not in written
        assert "| Hardware Family | `tpu7x` |" in written
        assert "| Error Code |" not in written
    elif case_name == "error_fail_closed":
        assert "| Commit | n/a |" in written
        assert "| Image Digest | n/a |" in written
        assert "| Hardware Family | `redacted` |" in written
        assert "| Error Code | `VALIDATION_ERROR` |" in written


def test_render_markdown_renders_allowlisted_public_links(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    expected_url = (
        "https://github.com/vllm-project/vllm-torchtpu/commit/"
        "61fafa7d90ce8383854f16c5b4ca84f61395b160"
    )
    payload["public_links"] = [{"label": "Commit", "url": expected_url}]
    summary_file = _write_json(tmp_path / "with_links.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(summary_file),
            "--step-summary",
            str(step_summary),
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 0
    assert capsys.readouterr().out == written
    assert "### Links" in written
    assert f"- [Commit]({expected_url})" in written


def test_negative_case_unknown_schema_version_fails_closed(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _load_golden()["negative_cases"]["unknown_schema_version"]
    summary_file = _write_json(tmp_path / "bad_schema.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(summary_file),
            "--step-summary",
            str(step_summary),
            "--run-id",
            "gh-run-fallback",
            "--config-id",
            "qwen3_5_35b_a3b_fp8_eval",
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert "| Error Code | `UNSUPPORTED_SCHEMA_VERSION` |" in written
    assert "**PASS**" not in written
    assert "99.0" not in written


def test_negative_case_nonempty_scores_never_render(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _load_golden()["negative_cases"]["nonempty_scores_must_not_render"]
    parsed = formatter.parse_summary(payload)
    assert not hasattr(parsed, "scores")

    summary_file = _write_json(tmp_path / "with_scores.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(summary_file),
            "--step-summary",
            str(step_summary),
        ]
    )

    stdout = capsys.readouterr().out
    written = step_summary.read_text(encoding="utf-8")
    assert rc == 0
    assert stdout == written
    assert "| Overall | **PASS** |" in written
    for forbidden in (
        "0.92",
        "1568.38",
        "gsm8k",
        "output_tokens_per_sec_per_chip",
    ):
        assert forbidden not in written
        assert forbidden not in stdout


def test_step_summary_uses_github_env_and_appends(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _load_golden()["golden_cases"]["pass_verdict_only"]
    summary_file = _write_json(tmp_path / "pass.json", payload)
    step_summary = tmp_path / "github_step_summary.md"
    step_summary.write_text("# Existing Header", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))

    rc = formatter.main(["--summary-json", str(summary_file)])

    stdout = capsys.readouterr().out
    written = step_summary.read_text(encoding="utf-8")
    assert rc == 0
    assert written == f"# Existing Header\n{stdout}"


def test_missing_file_returns_error(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "does_not_exist.json"
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(missing),
            "--step-summary",
            str(step_summary),
            "--run-id",
            "12345",
            "--config-id",
            "qwen3_5_35b_a3b_fp8_eval",
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert "| Error Code | `MISSING_SUMMARY` |" in written
    assert "`12345`" in written


def test_omitted_summary_path_returns_error(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(["--step-summary", str(step_summary)])

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert "| Error Code | `MISSING_SUMMARY` |" in written


@pytest.mark.parametrize(
    "raw_content",
    [
        "{not valid json",
        "",
        '["not", "an", "object"]',
        "42",
    ],
)
def test_malformed_json_returns_error_without_echoing_payload(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    raw_content: str,
) -> None:
    bad_file = tmp_path / "malformed.json"
    bad_file.write_text(raw_content, encoding="utf-8")
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(bad_file),
            "--step-summary",
            str(step_summary),
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert "| Error Code | `MALFORMED_JSON` |" in written
    assert "{not valid json" not in written


def test_timeout_mode_renders_deterministic_error(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--timeout",
            "--timeout-minutes",
            "280",
            "--run-id",
            "987654321",
            "--config-id",
            "qwen3_5_35b_a3b_fp8_eval",
            "--step-summary",
            str(step_summary),
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert "| Accuracy | ERROR |" in written
    assert "| Speed | ERROR |" in written
    assert "| Error Code | `POLL_TIMEOUT` |" in written
    assert "`987654321`" in written
    assert "`qwen3_5_35b_a3b_fp8_eval`" in written
    assert "280-minute" in written


@pytest.mark.parametrize(
    "mutator_name",
    [
        "missing_schema_version",
        "missing_overall_status",
        "unknown_overall_status",
        "unknown_accuracy_status",
        "unknown_speed_status",
        "empty_run_id",
        "missing_config_id",
        "whitespace_generated_at",
        "non_dict_scores",
        "non_list_public_links",
        "non_string_commit_sha",
        "non_bool_redacted_hardware",
    ],
)
def test_boundary_validation_rejects_invalid_fields(
    tmp_path: pathlib.Path,
    mutator_name: str,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    if mutator_name == "missing_schema_version":
        del payload["schema_version"]
    elif mutator_name == "missing_overall_status":
        del payload["overall_status"]
    elif mutator_name == "unknown_overall_status":
        payload["overall_status"] = "SECRET_STATUS"
    elif mutator_name == "unknown_accuracy_status":
        payload["accuracy_status"] = "RUNNING"
    elif mutator_name == "unknown_speed_status":
        payload["speed_status"] = "SKIPPED"
    elif mutator_name == "empty_run_id":
        payload["run_id"] = ""
    elif mutator_name == "missing_config_id":
        del payload["config_id"]
    elif mutator_name == "whitespace_generated_at":
        payload["generated_at"] = "   "
    elif mutator_name == "non_dict_scores":
        payload["scores"] = [0.92]
    elif mutator_name == "non_list_public_links":
        payload["public_links"] = "https://github.com/vllm-project/vllm-torchtpu/pull/1"
    elif mutator_name == "non_string_commit_sha":
        payload["commit_sha"] = 123456
    elif mutator_name == "non_bool_redacted_hardware":
        payload["redacted_hardware"] = "true"

    summary_file = _write_json(tmp_path / f"{mutator_name}.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        ["--summary-json", str(summary_file), "--step-summary", str(step_summary)]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert "| Overall | **ERROR** |" in written
    assert "SECRET_STATUS" not in written


_REPO_URL = "https://github.com/vllm-project/vllm-torchtpu"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://github.com/vllm-project/vllm-torchtpu/commit/abc1234",
        _REPO_URL,
        f"{_REPO_URL}/",
        f"{_REPO_URL}-evil/commit/abc1234",
        "https://github.com/other-org/other-repo/commit/abc1234",
        f"{_REPO_URL}/../other/commit/abc1234",
        f"{_REPO_URL}/%2e%2e/other/commit/abc1234",
        "https://user@github.com/vllm-project/vllm-torchtpu/commit/abc1234",
        "https://github.com:443/vllm-project/vllm-torchtpu/commit/abc1234",
        "https://evil.example.com/vllm-project/vllm-torchtpu/commit/abc1234",
        "gs://example-bucket/public_eval_summary.json",
        f"{_REPO_URL}/commit/abc) [x](https://evil.example.com",
    ],
)
def test_disallowed_public_links_rejected_without_echoing_url(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    bad_url: str,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    payload["public_links"] = [{"label": "Bad Link", "url": bad_url}]
    summary_file = _write_json(tmp_path / "bad_link.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        ["--summary-json", str(summary_file), "--step-summary", str(step_summary)]
    )

    stdout = capsys.readouterr().out
    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert stdout == written
    assert "| Overall | **ERROR** |" in written
    assert "| Error Code | `DISALLOWED_PUBLIC_LINK` |" in written
    assert bad_url not in written
    assert "evil.example.com" not in written
    assert "example-bucket" not in written


@pytest.mark.parametrize(
    "good_url",
    [
        f"{_REPO_URL}/commit/61fafa7d90ce8383854f16c5b4ca84f61395b160",
        f"{_REPO_URL}/actions/runs/19482710421",
        f"{_REPO_URL}/pull/1234",
    ],
)
def test_allowlisted_public_urls_accepted(good_url: str) -> None:
    assert formatter.is_allowed_public_url(good_url) is True


@pytest.mark.parametrize(
    ("field", "raw_value", "expected_line"),
    [
        ("config_id", "cfg|injected|col", "| Config | `cfg\\|injected\\|col` |"),
        ("run_id", "run`code`id", "| Run ID | `run'code'id` |"),
        (
            "hardware_family",
            "tpu7x\n| Evil | Row |",
            "| Hardware Family | `tpu7x \\| Evil \\| Row \\|` |",
        ),
        ("commit_sha", "abc\rdef\r\nghi", "| Commit | `abc def ghi` |"),
        (
            "error_code",
            "ERR|`x`\r\n\tmore",
            "| Error Code | `ERR\\|'x' more` |",
        ),
        (
            "detail",
            "line1\r\nline2 | `code`",
            "> Error: line1 line2 \\| 'code'",
        ),
    ],
)
def test_render_markdown_sanitizes_table_cells(
    field: str,
    raw_value: str,
    expected_line: str,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    detail: str | None = None
    if field == "detail":
        detail = raw_value
    else:
        payload[field] = raw_value

    rendered = formatter.render_markdown(
        formatter.parse_summary(payload),
        detail=detail,
    )
    assert expected_line in rendered.splitlines()


@pytest.mark.parametrize(
    ("raw_label", "expected_label"),
    [
        ("Commit [main]", "Commit \\[main\\]"),
        (
            "Click](https://evil.example)[here",
            "Click\\]\\(https\\:\\/\\/evil\\.example\\)\\[here",
        ),
        (
            r"Click\](https://evil.example)",
            r"Click\\\]\(https\:\/\/evil\.example\)",
        ),
        (
            '<a href="https://evil.example">Click</a>',
            r"\<a href\=\"https\:\/\/evil\.example\"\>Click\<\/a\>",
        ),
        ("Commit\nLine2", "Commit Line2"),
        ("Run\r[1]\r\n\t[2]", "Run \\[1\\] \\[2\\]"),
    ],
)
def test_render_markdown_sanitizes_link_labels(
    raw_label: str,
    expected_label: str,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    url = f"{_REPO_URL}/commit/61fafa7d90ce8383854f16c5b4ca84f61395b160"
    payload["public_links"] = [{"label": raw_label, "url": url}]

    rendered = formatter.render_markdown(formatter.parse_summary(payload))
    assert f"- [{expected_label}]({url})" in rendered.splitlines()


@pytest.mark.parametrize(
    ("accuracy_status", "speed_status", "expected_rc"),
    [
        ("PASS", "NOT_GATED", 0),
        ("NOT_GATED", "PASS", 0),
        ("PASS", "PASS", 0),
        ("FAIL", "PASS", 1),
        ("PASS", "FAIL", 1),
        ("ERROR", "PASS", 1),
        ("PASS", "ERROR", 1),
        ("NOT_GATED", "NOT_GATED", 1),
    ],
)
def test_pass_verdict_requires_consistent_sub_statuses(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    accuracy_status: str,
    speed_status: str,
    expected_rc: int,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    payload["overall_status"] = "PASS"
    payload["accuracy_status"] = accuracy_status
    payload["speed_status"] = speed_status
    summary_file = _write_json(tmp_path / "status_consistency.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        ["--summary-json", str(summary_file), "--step-summary", str(step_summary)]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == expected_rc
    assert capsys.readouterr().out == written
    if expected_rc == 0:
        assert "| Overall | **PASS** |" in written
    else:
        assert "| Overall | **ERROR** |" in written
        assert "| Error Code | `INCONSISTENT_STATUS` |" in written
        assert "**PASS**" not in written


@pytest.mark.parametrize(
    ("case_name", "raw_text", "expected_error_code"),
    [
        (
            "huge_integer_value_error",
            '{"schema_version": "1.0", "n": ' + ("9" * 5000) + "}",
            "MALFORMED_JSON",
        ),
        (
            "deep_nesting_recursion_error",
            ("[" * 100000) + ("]" * 100000),
            "MALFORMED_JSON",
        ),
        (
            "nfkc_invalid_url_host_value_error",
            None,
            "DISALLOWED_PUBLIC_LINK",
        ),
    ],
)
def test_extreme_json_and_invalid_url_host_fail_closed(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    raw_text: str | None,
    expected_error_code: str,
) -> None:
    summary_file = tmp_path / f"{case_name}.json"
    if raw_text is None:
        payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
        payload["public_links"] = [
            {
                "label": "NFKC Host",
                "url": "https://github.com\u2100/vllm-project/vllm-torchtpu/commit/abc",
            }
        ]
        summary_file.write_text(json.dumps(payload), encoding="utf-8")
    else:
        summary_file.write_text(raw_text, encoding="utf-8")
    step_summary = tmp_path / "step_summary.md"

    assert formatter.is_in_progress_file(summary_file) is False
    rc = formatter.main(
        ["--summary-json", str(summary_file), "--step-summary", str(step_summary)]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == 1
    assert capsys.readouterr().out == written
    assert "| Overall | **ERROR** |" in written
    assert f"| Error Code | `{expected_error_code}` |" in written


@pytest.mark.parametrize(
    ("redacted_hardware", "expect_rendered"),
    [
        (True, True),
        (False, False),
        (None, False),
    ],
)
def test_render_markdown_renders_hardware_family_only_when_redacted_true(
    redacted_hardware: bool | None,
    expect_rendered: bool,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    payload["hardware_family"] = "secret-chip-99"
    if redacted_hardware is None:
        payload.pop("redacted_hardware", None)
    else:
        payload["redacted_hardware"] = redacted_hardware

    rendered = formatter.render_markdown(formatter.parse_summary(payload))
    if expect_rendered:
        assert "| Hardware Family | `secret-chip-99` |" in rendered.splitlines()
    else:
        assert "| Hardware Family | n/a |" in rendered.splitlines()
        assert "secret-chip-99" not in rendered


@pytest.mark.parametrize(
    ("requested_config_id", "expected_rc"),
    [
        ("qwen3_5_35b_a3b_fp8_eval", 0),
        ("other_config_id", 1),
    ],
)
def test_main_verifies_config_id_against_cli_flag(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    requested_config_id: str,
    expected_rc: int,
) -> None:
    payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    summary_file = _write_json(tmp_path / "pass.json", payload)
    step_summary = tmp_path / "step_summary.md"

    rc = formatter.main(
        [
            "--summary-json",
            str(summary_file),
            "--step-summary",
            str(step_summary),
            "--run-id",
            "19482710421",
            "--config-id",
            requested_config_id,
        ]
    )

    written = step_summary.read_text(encoding="utf-8")
    assert rc == expected_rc
    assert capsys.readouterr().out == written
    if expected_rc == 0:
        assert "| Overall | **PASS** |" in written
    else:
        assert "| Overall | **ERROR** |" in written
        assert "| Error Code | `CONFIG_MISMATCH` |" in written
        assert f"| Config | `{requested_config_id}` |" in written
        assert "**PASS**" not in written


@pytest.mark.parametrize(
    ("schema_version", "status", "expected_rc"),
    [
        ("1.0", "PENDING", 0),
        ("1.0", "QUEUED", 0),
        ("1.0", "RUNNING", 0),
        ("99.0", "RUNNING", 1),
        ("1.0", "PASS", 1),
        ("1.0", "FAIL", 1),
        ("1.0", "NOT_GATED", 1),
        ("1.0", "ERROR", 1),
    ],
)
def test_is_in_progress_flag(
    tmp_path: pathlib.Path,
    schema_version: str,
    status: str,
    expected_rc: int,
) -> None:
    summary_file = _write_json(
        tmp_path / "status.json",
        {"schema_version": schema_version, "overall_status": status},
    )
    assert (
        formatter.main(["--summary-json", str(summary_file), "--is-in-progress"])
        == expected_rc
    )


def test_ubench_eval_workflow_security_contract() -> None:
    workflow_text = _WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)

    # PyYAML 1.1 parses bare `on:` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}

    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"config_id", "ref_type", "target_ref"}
    assert inputs["config_id"]["type"] == "choice"
    assert set(inputs["config_id"]["options"]) == {
        "qwen3_5_35b_a3b_fp8_eval",
    }
    assert inputs["ref_type"]["type"] == "choice"
    assert set(inputs["ref_type"]["options"]) == {"main", "nightly"}
    assert inputs["target_ref"]["type"] == "string"

    assert workflow["permissions"] == {"contents": "read"}

    job = workflow["jobs"]["ubench-eval"]
    assert job["timeout-minutes"] < 360
    assert "vars.UBENCH_EVAL_LIVE == 'true'" in job["if"]
    assert "vars.UBENCH_EVAL_STATUS_BASE_URL" in workflow_text
    assert "format_ubench_eval_summary.py" in workflow_text

    # Untrusted workflow inputs must never be interpolated directly into run blocks.
    for step in job["steps"]:
        run_block = step.get("run", "")
        assert "${{ inputs." not in run_block


_EXPECTED_RUN_NAME_TEMPLATE = (
    "uBench Eval | config=${{ inputs.config_id }} "
    "| ref_type=${{ inputs.ref_type }} "
    "| target_ref=${{ inputs.target_ref }}"
)
_RUN_NAME_WIRE_PATTERN = re.compile(
    r"^uBench Eval \| config=(?P<config_id>[A-Za-z0-9_.-]+) "
    r"\| ref_type=(?P<ref_type>main|nightly) "
    r"\| target_ref=(?P<target_ref>[A-Za-z0-9]+)$"
)


def _load_validate_inputs_script() -> str:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    validate_step = next(
        step
        for step in workflow["jobs"]["ubench-eval"]["steps"]
        if step.get("name") == "Validate inputs and configuration"
    )
    return str(validate_step["run"])


def test_ubench_eval_workflow_run_name_wire_protocol() -> None:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert "run-name" in workflow
    run_name = workflow["run-name"]
    assert run_name == _EXPECTED_RUN_NAME_TEMPLATE

    for config_id, ref_type, target_ref in (
        ("qwen3_5_35b_a3b_fp8_eval", "main", "61fafa7"),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7d90ce8383854f16c5b4ca84f61395b160",
        ),
        ("qwen3_5_35b_a3b_fp8_eval", "nightly", "20261210"),
    ):
        rendered = (
            run_name.replace("${{ inputs.config_id }}", config_id)
            .replace("${{ inputs.ref_type }}", ref_type)
            .replace("${{ inputs.target_ref }}", target_ref)
        )
        match = _RUN_NAME_WIRE_PATTERN.match(rendered)
        assert match is not None
        assert match.groupdict() == {
            "config_id": config_id,
            "ref_type": ref_type,
            "target_ref": target_ref,
        }


@pytest.mark.parametrize(
    ("config_id", "ref_type", "target_ref", "status_base_url", "expected_rc"),
    [
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7",
            "https://example.invalid/ubench-eval",
            0,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7d90ce8383854f16c5b4ca84f61395b160",
            "https://example.invalid/ubench-eval",
            0,
        ),
        (
            "qwen3_5_397b_a17b_fp8_disagg_eval",
            "main",
            "61fafa7",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "nightly",
            "20261210",
            "https://example.invalid/ubench-eval",
            0,
        ),
        (
            "not_allowlisted_config",
            "main",
            "61fafa7",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "not-a-hex-sha",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "nightly",
            "20260230",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "nightly",
            "2026121",
            "https://example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7",
            "http://insecure.example.invalid/ubench-eval",
            1,
        ),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7",
            "",
            1,
        ),
    ],
)
def test_ubench_eval_workflow_input_validation_script(
    config_id: str,
    ref_type: str,
    target_ref: str,
    status_base_url: str,
    expected_rc: int,
) -> None:
    env = {
        **os.environ,
        "CONFIG_ID": config_id,
        "REF_TYPE": ref_type,
        "TARGET_REF": target_ref,
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
        "STATUS_BASE_URL": status_base_url,
    }
    result = subprocess.run(
        ["bash", "-c", _load_validate_inputs_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_rc


@pytest.mark.parametrize("bad_attempt", ["", "abc", "1a", "-1"])
def test_ubench_eval_workflow_rejects_invalid_run_attempt(bad_attempt: str) -> None:
    env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "main",
        "TARGET_REF": "61fafa7",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": bad_attempt,
        "STATUS_BASE_URL": "https://example.invalid/ubench-eval",
    }
    result = subprocess.run(
        ["bash", "-c", _load_validate_inputs_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Invalid GitHub run_attempt." in result.stderr


def test_ubench_eval_workflow_input_validation_ignores_cwd_calendar_dir(
    tmp_path: pathlib.Path,
) -> None:
    calendar_dir = tmp_path / "calendar"
    calendar_dir.mkdir()
    (calendar_dir / "__init__.py").write_text("", encoding="utf-8")
    script = _load_validate_inputs_script()
    base_env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "nightly",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "1",
        "STATUS_BASE_URL": "https://example.invalid/ubench-eval",
    }

    valid = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**base_env, "TARGET_REF": "20261210"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr
    assert "Validated uBench eval request:" in valid.stdout

    invalid = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**base_env, "TARGET_REF": "20260230"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 1
    assert "must be a valid YYYYMMDD calendar date" in invalid.stderr
    assert "Traceback" not in invalid.stderr


def test_ubench_eval_workflow_poll_timeout_matches_budget(
    tmp_path: pathlib.Path,
) -> None:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = workflow["jobs"]["ubench-eval"]
    poll_step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Poll evaluation summary and render verdict"
    )
    poll_env = poll_step["env"]
    assert "TIMEOUT_MINUTES" not in poll_env

    poll_budget_seconds = int(poll_env["POLL_BUDGET_SECONDS"])
    assert poll_budget_seconds > 0
    assert poll_budget_seconds % 60 == 0
    assert poll_budget_seconds // 60 < job["timeout-minutes"]
    assert '--timeout-minutes "$(( POLL_BUDGET_SECONDS / 60 ))"' in poll_step["run"]
    assert poll_env["RUN_ATTEMPT"] == "${{ github.run_attempt }}"
    assert (
        'SUMMARY_URL="${STATUS_BASE_URL%/}/${RUN_ID}/${RUN_ATTEMPT}/public_eval_summary.json"'
        in poll_step["run"]
    )

    step_summary = tmp_path / "step_summary.md"
    static_env = {
        key: str(value)
        for key, value in poll_env.items()
        if not str(value).startswith("${{")
    }
    env = {
        **os.environ,
        **static_env,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
        "STATUS_BASE_URL": "https://example.invalid/ubench-eval",
        "POLL_BUDGET_SECONDS": "0",
        "GITHUB_STEP_SUMMARY": str(step_summary),
    }
    result = subprocess.run(
        ["bash", "-c", str(poll_step["run"])],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    written = step_summary.read_text(encoding="utf-8")
    assert "| Error Code | `POLL_TIMEOUT` |" in written
    assert "within the 0-minute poll budget." in written


def test_ubench_eval_workflow_poll_loop_retries_then_renders_pass(
    tmp_path: pathlib.Path,
) -> None:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    poll_step = next(
        step
        for step in workflow["jobs"]["ubench-eval"]["steps"]
        if step.get("name") == "Poll evaluation summary and render verdict"
    )

    running_payload = {"schema_version": "1.0", "overall_status": "RUNNING"}
    pass_payload = copy.deepcopy(_load_golden()["golden_cases"]["pass_verdict_only"])
    running_file = _write_json(tmp_path / "running.json", running_payload)
    pass_file = _write_json(tmp_path / "pass.json", pass_payload)
    calls_log = tmp_path / "curl_calls.log"
    step_summary = tmp_path / "step_summary.md"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub_curl = bin_dir / "curl"
    stub_curl.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'out_file=""\n'
        'url=""\n'
        "while (( $# > 0 )); do\n"
        '  case "$1" in\n'
        '    -o) out_file="$2"; shift 2 ;;\n'
        "    -w|--connect-timeout|--max-time) shift 2 ;;\n"
        "    -*) shift ;;\n"
        '    *) url="$1"; shift ;;\n'
        "  esac\n"
        "done\n"
        'echo "${url}" >> "${STUB_CALLS_LOG}"\n'
        'count="$(wc -l < "${STUB_CALLS_LOG}")"\n'
        "if (( count == 1 )); then\n"
        '  : > "${out_file}"\n'
        '  printf "404"\n'
        "elif (( count == 2 )); then\n"
        '  cp "${STUB_RUNNING_JSON}" "${out_file}"\n'
        '  printf "200"\n'
        "else\n"
        '  cp "${STUB_PASS_JSON}" "${out_file}"\n'
        '  printf "200"\n'
        "fi\n",
        encoding="utf-8",
    )
    stub_curl.chmod(stub_curl.stat().st_mode | stat.S_IXUSR)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
        "STATUS_BASE_URL": "https://example.invalid/ubench-eval",
        "POLL_INTERVAL_SECONDS": "0",
        "POLL_BUDGET_SECONDS": "10",
        "GITHUB_STEP_SUMMARY": str(step_summary),
        "STUB_CALLS_LOG": str(calls_log),
        "STUB_RUNNING_JSON": str(running_file),
        "STUB_PASS_JSON": str(pass_file),
    }
    result = subprocess.run(
        ["bash", "-c", str(poll_step["run"])],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    recorded_urls = calls_log.read_text(encoding="utf-8").splitlines()
    expected_url = (
        "https://example.invalid/ubench-eval/19482710421/2/public_eval_summary.json"
    )
    assert recorded_urls == [expected_url, expected_url, expected_url]
    written = step_summary.read_text(encoding="utf-8")
    assert "| Overall | **PASS** |" in written
    assert "| Config | `qwen3_5_35b_a3b_fp8_eval` |" in written
    assert "| Hardware Family | `tpu7x` |" in written
