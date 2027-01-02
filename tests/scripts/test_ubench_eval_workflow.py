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
"""Contract tests for `.github/workflows/ubench-eval.yml` and its request script."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "ubench-eval.yml"
_SCRIPT_PATH = _REPO_ROOT / ".github" / "scripts" / "ubench_eval_request.py"

_SPEC = importlib.util.spec_from_file_location("ubench_eval_request", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
ubench_eval_request = importlib.util.module_from_spec(_SPEC)
sys.modules["ubench_eval_request"] = ubench_eval_request
_SPEC.loader.exec_module(ubench_eval_request)

_ALLOWLISTED_EVAL_ID = "qwen3_5_35b_a3b_fp8_eval"
_VALID_SHA40 = "d692d7ba3bd52ab0be809073392d2886c9010e29"
_OTHER_SHA40 = "61fafa7d90ce8383854f16c5b4ca84f61395b160"

_EXPECTED_RUN_NAME = (
    "uBench Eval | config=${{ inputs.config_id }} "
    "| ref_type=${{ inputs.ref_type }} | target_ref=${{ inputs.target_ref }}"
)
_DISPATCH_RUN_NAME_WIRE_PATTERN = re.compile(
    r"^uBench Eval \| config=(?P<config_id>[A-Za-z0-9_.-]+) "
    r"\| ref_type=(?P<ref_type>main|nightly|pr) "
    r"\| target_ref=(?P<target_ref>[A-Za-z0-9@]+)$"
)
_GITHUB_ENV_KEYS = (
    "GITHUB_EVENT_NAME",
    "GITHUB_EVENT_PATH",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_STEP_SUMMARY",
)


def _base_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GITHUB_ENV_KEYS}


def _make_dispatch_payload(
    config_id: object = _ALLOWLISTED_EVAL_ID,
    ref_type: object = "main",
    target_ref: object = "61fafa7",
) -> dict[str, Any]:
    return {
        "inputs": {
            "config_id": config_id,
            "ref_type": ref_type,
            "target_ref": target_ref,
        },
        "ref": "refs/heads/main",
        "repository": {"full_name": "vllm-project/vllm-torchtpu"},
    }


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    *,
    event_name: str,
    payload: object,
    run_id: str = "19482710421",
    run_attempt: str = "1",
    step_summary: pathlib.Path | None = None,
) -> tuple[int, str, str]:
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(payload), encoding="utf-8")
    for key in _GITHUB_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", run_attempt)
    if step_summary is not None:
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))

    exit_code = 0
    try:
        ubench_eval_request.main()
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def _run_script_subprocess(
    tmp_path: pathlib.Path,
    *,
    event_name: str,
    payload: object,
    script_path: pathlib.Path = _SCRIPT_PATH,
    isolated: bool = True,
    pythonpath: pathlib.Path | None = None,
    run_id: str = "19482710421",
    run_attempt: str = "1",
    step_summary: pathlib.Path | None = None,
    cwd: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(payload), encoding="utf-8")
    env = {
        **_base_env(),
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_RUN_ID": run_id,
        "GITHUB_RUN_ATTEMPT": run_attempt,
    }
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    if step_summary is not None:
        env["GITHUB_STEP_SUMMARY"] = str(step_summary)
    argv = [sys.executable, *(["-I"] if isolated else []), str(script_path)]
    return subprocess.run(
        argv,
        cwd=cwd or tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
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
    assert inputs["config_id"]["options"] == sorted(
        ubench_eval_request.ALLOWED_EVAL_IDS
    )
    assert inputs["ref_type"]["type"] == "choice"
    assert inputs["ref_type"]["default"] == "nightly"
    assert inputs["ref_type"]["options"] == ["nightly", "main", "pr"]
    assert inputs["target_ref"]["type"] == "string"

    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in workflow_text
    assert "UBENCH_EVAL_STATUS_BASE_URL" not in workflow_text
    assert "format_ubench_eval_summary" not in workflow_text

    concurrency = workflow["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    assert "\n" not in concurrency["group"]
    expected_group = (
        "ubench-eval-${{ inputs.config_id }}"
        "-${{ inputs.ref_type }}-${{ inputs.target_ref }}"
    )
    assert concurrency["group"] == expected_group

    job = workflow["jobs"]["ubench-eval"]
    assert job["name"] == "Record uBench Eval Request"
    assert job["timeout-minutes"] == 5
    job_if = job["if"]
    assert "github.repository == 'vllm-project/vllm-torchtpu'" in job_if
    assert "inputs.ref_type != 'pr'" in job_if
    assert "vars.UBENCH_EVAL_LIVE == 'true'" in job_if
    assert "inputs.ref_type == 'pr'" in job_if
    assert "vars.UBENCH_EVAL_PR_DISPATCH_LIVE == 'true'" in job_if

    # Sparse checkout of default-branch `.github/scripts` only, then isolated
    # Python execution with zero expression interpolation or env forwarding.
    assert len(job["steps"]) == 2
    checkout_step, run_step = job["steps"]
    assert checkout_step["uses"] == "actions/checkout@v4"
    assert checkout_step["with"] == {
        "ref": "${{ github.event.repository.default_branch }}",
        "sparse-checkout": ".github/scripts",
        "fetch-depth": 1,
        "persist-credentials": False,
    }
    assert "uses" not in run_step
    assert "env" not in run_step
    assert (
        run_step["run"].strip() == "python3 -I .github/scripts/ubench_eval_request.py"
    )
    assert "${{" not in run_step["run"]


def test_ubench_eval_workflow_run_name_wire_protocol() -> None:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    run_name = workflow["run-name"]
    assert "\n" not in run_name
    assert run_name == _EXPECTED_RUN_NAME

    for config_id, ref_type, target_ref in (
        (_ALLOWLISTED_EVAL_ID, "main", "61fafa7"),
        (_ALLOWLISTED_EVAL_ID, "main", _OTHER_SHA40),
        (_ALLOWLISTED_EVAL_ID, "nightly", "20261210"),
        ("qwen3.5-35b-fp8-tp4-ep", "pr", f"5035@{_VALID_SHA40}"),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40}"),
    ):
        rendered = (
            run_name.replace("${{ inputs.config_id }}", config_id)
            .replace("${{ inputs.ref_type }}", ref_type)
            .replace("${{ inputs.target_ref }}", target_ref)
        )
        assert "${{" not in rendered
        match = _DISPATCH_RUN_NAME_WIRE_PATTERN.match(rendered)
        assert match is not None
        assert match.groupdict() == {
            "config_id": config_id,
            "ref_type": ref_type,
            "target_ref": target_ref,
        }


@pytest.mark.parametrize(
    ("config_id", "ref_type", "target_ref", "expected_rc"),
    [
        (_ALLOWLISTED_EVAL_ID, "main", "61fafa7", 0),
        (_ALLOWLISTED_EVAL_ID, "main", _OTHER_SHA40, 0),
        (_ALLOWLISTED_EVAL_ID, "main", _OTHER_SHA40.upper(), 0),
        (_ALLOWLISTED_EVAL_ID, "nightly", "20261210", 0),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40}", 0),
        ("qwen3.5-35b-fp8-tp4-ep", "main", "61fafa7", 1),
        ("qwen3.5-35b-fp8-tp4-ep", "nightly", "20261210", 1),
        ("qwen3.5-35b-fp8-tp4-ep", "pr", f"5035@{_VALID_SHA40}", 1),
        ("qwen3_5_397b_a17b_fp8_disagg_eval", "main", "61fafa7", 1),
        ("not_allowlisted_config", "main", "61fafa7", 1),
        (_ALLOWLISTED_EVAL_ID, "main", "61fafa", 1),
        (_ALLOWLISTED_EVAL_ID, "main", "not-a-hex-sha", 1),
        (_ALLOWLISTED_EVAL_ID, "main", "61fafa7\n", 1),
        (_ALLOWLISTED_EVAL_ID, "nightly", "20260230", 1),
        (_ALLOWLISTED_EVAL_ID, "nightly", "2026121", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", "61fafa7", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", "5035@61fafa7", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"0@{_VALID_SHA40}", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"05035@{_VALID_SHA40}", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"-5@{_VALID_SHA40}", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40.upper()}", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40}@extra", 1),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40}\n", 1),
        (_ALLOWLISTED_EVAL_ID, "tag", "v1.0.0", 1),
    ],
)
def test_ubench_eval_workflow_dispatch_validation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    config_id: str,
    ref_type: str,
    target_ref: str,
    expected_rc: int,
) -> None:
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(config_id, ref_type, target_ref),
        run_attempt="2",
    )
    assert rc == expected_rc, stderr


@pytest.mark.parametrize("bad_run_id", ["", "0", "abc", "12a", "-1", "19482710421\n"])
def test_ubench_eval_workflow_rejects_invalid_run_id(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    bad_run_id: str,
) -> None:
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(),
        run_id=bad_run_id,
    )
    assert rc == 1
    assert "Invalid GitHub run_id." in stderr


@pytest.mark.parametrize("bad_attempt", ["", "0", "abc", "1a", "-1", "1\n"])
def test_ubench_eval_workflow_rejects_invalid_run_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    bad_attempt: str,
) -> None:
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(),
        run_attempt=bad_attempt,
    )
    assert rc == 1
    assert "Invalid GitHub run_attempt." in stderr


def test_ubench_eval_workflow_rejects_unsupported_event_and_bad_payloads(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    for bad_event in ("pull_request", "issue_comment"):
        rc, _stdout, stderr = _run_main(
            monkeypatch,
            capsys,
            tmp_path,
            event_name=bad_event,
            payload=_make_dispatch_payload(),
        )
        assert rc == 1
        assert "Unsupported GitHub event." in stderr

    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=["not", "an", "object"],
    )
    assert rc == 1
    assert "JSON object" in stderr
    assert "Traceback" not in stderr

    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload={"ref": "refs/heads/main"},
    )
    assert rc == 1
    assert "Missing workflow_dispatch inputs object." in stderr

    # GitHub API workflow_dispatch payloads may omit ref_type when relying on
    # `default: nightly`.
    rc, stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload={
            "inputs": {
                "config_id": _ALLOWLISTED_EVAL_ID,
                "target_ref": "20261210",
            },
            "ref": "refs/heads/main",
        },
    )
    assert rc == 0, stderr
    assert "ref_type=nightly" in stdout

    malformed_path = tmp_path / "broken.json"
    malformed_path.write_text("{not-json", encoding="utf-8")
    for key in _GITHUB_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(malformed_path))
    monkeypatch.setenv("GITHUB_RUN_ID", "19482710421")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    with pytest.raises(SystemExit) as exc:
        ubench_eval_request.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Failed to read or parse GITHUB_EVENT_PATH JSON." in captured.err
    assert "Traceback" not in captured.err


def test_ubench_eval_workflow_ignores_stdlib_shadowing_with_isolated_flag(
    tmp_path: pathlib.Path,
) -> None:
    calendar_dir = tmp_path / "calendar"
    calendar_dir.mkdir()
    (calendar_dir / "__init__.py").write_text(
        "raise RuntimeError('boom')", encoding="utf-8"
    )
    (tmp_path / "json.py").write_text("raise RuntimeError('boom')", encoding="utf-8")
    copied_script = tmp_path / "ubench_eval_request.py"
    shutil.copy2(_SCRIPT_PATH, copied_script)

    valid_payload = _make_dispatch_payload(
        config_id=_ALLOWLISTED_EVAL_ID,
        ref_type="nightly",
        target_ref="20261210",
    )

    # Without `-I`, the shadowing modules in `PYTHONPATH` / script dir trigger boom.
    non_isolated = _run_script_subprocess(
        tmp_path,
        event_name="workflow_dispatch",
        payload=valid_payload,
        script_path=copied_script,
        isolated=False,
        pythonpath=tmp_path,
        cwd=tmp_path,
    )
    assert non_isolated.returncode != 0
    assert "boom" in non_isolated.stderr

    # With `-I`, both script-directory and PYTHONPATH shadowing are ignored.
    valid_nightly = _run_script_subprocess(
        tmp_path,
        event_name="workflow_dispatch",
        payload=valid_payload,
        script_path=copied_script,
        isolated=True,
        pythonpath=tmp_path,
        cwd=tmp_path,
    )
    assert valid_nightly.returncode == 0, valid_nightly.stderr
    assert "Validated uBench eval request: request_id=gh-run-19482710421-1" in (
        valid_nightly.stdout
    )

    invalid_nightly = _run_script_subprocess(
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(
            config_id=_ALLOWLISTED_EVAL_ID,
            ref_type="nightly",
            target_ref="20260230",
        ),
        script_path=copied_script,
        isolated=True,
        pythonpath=tmp_path,
        cwd=tmp_path,
    )
    assert invalid_nightly.returncode == 1
    assert "must be a valid YYYYMMDD calendar date" in invalid_nightly.stderr
    assert "Traceback" not in invalid_nightly.stderr


def test_ubench_eval_workflow_writes_safe_dispatch_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    step_summary = tmp_path / "step_summary.md"
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(
            config_id=_ALLOWLISTED_EVAL_ID,
            ref_type="nightly",
            target_ref="20261211",
        ),
        run_attempt="2",
        step_summary=step_summary,
    )
    assert rc == 0, stderr
    written = step_summary.read_text(encoding="utf-8")
    assert "## uBench Eval Request Recorded" in written
    assert "| Request ID | `gh-run-19482710421-2` |" in written
    assert "| Event | `workflow_dispatch` |" in written
    assert f"| Config | `{_ALLOWLISTED_EVAL_ID}` |" in written
    assert "| Ref Type | `nightly` |" in written
    assert "| Target Ref | `20261211` |" in written

    pr_summary = tmp_path / "pr_dispatch_summary.md"
    pr_rc, _pr_stdout, pr_stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(
            config_id=_ALLOWLISTED_EVAL_ID,
            ref_type="pr",
            target_ref=f"5035@{_VALID_SHA40}",
        ),
        run_attempt="1",
        step_summary=pr_summary,
    )
    assert pr_rc == 0, pr_stderr
    pr_written = pr_summary.read_text(encoding="utf-8")
    assert f"| Config | `{_ALLOWLISTED_EVAL_ID}` |" in pr_written
    assert "| Ref Type | `pr` |" in pr_written
    assert f"| Target Ref | `5035@{_VALID_SHA40}` |" in pr_written

    for path in (step_summary, pr_summary):
        internal_check = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "tools" / "check_internal_refs.py"),
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert internal_check.returncode == 0, internal_check.stdout
