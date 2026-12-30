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

_EXPECTED_RUN_NAME_EXPRESSION = (
    "${{ github.event_name == 'issue_comment' && "
    "format('uBench Eval | pr={0} | comment={1}', "
    "github.event.issue.number, github.event.comment.id) || "
    "format('uBench Eval | config={0} | ref_type={1} | target_ref={2}', "
    "inputs.config_id, inputs.ref_type, inputs.target_ref) }}"
)
_DISPATCH_RUN_NAME_WIRE_PATTERN = re.compile(
    r"^uBench Eval \| config=(?P<config_id>[A-Za-z0-9_.-]+) "
    r"\| ref_type=(?P<ref_type>main|nightly|pr) "
    r"\| target_ref=(?P<target_ref>[A-Za-z0-9@]+)$"
)
_COMMENT_RUN_NAME_WIRE_PATTERN = re.compile(
    r"^uBench Eval \| pr=(?P<pr_number>[1-9][0-9]*) "
    r"\| comment=(?P<comment_id>[1-9][0-9]*)$"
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


def _make_issue_comment_payload(
    body: object = f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}",
    *,
    action: object = "created",
    pr_number: object = 5035,
    pull_request: object = None,
    include_pull_request: bool = True,
    comment_id: object = 2987654321,
    author_association: object = "COLLABORATOR",
    comment_user_type: object = "User",
    comment_user_id: object = 257918665,
    sender_type: object = "User",
    sender_id: object = 257918665,
) -> dict[str, Any]:
    issue: dict[str, Any] = {"number": pr_number}
    if include_pull_request:
        issue["pull_request"] = (
            pull_request
            if pull_request is not None
            else {
                "url": "https://api.github.com/repos/vllm-project/vllm-torchtpu/pulls/5035"
            }
        )
    return {
        "action": action,
        "issue": issue,
        "comment": {
            "id": comment_id,
            "body": body,
            "author_association": author_association,
            "user": {
                "id": comment_user_id,
                "login": "reviewer",
                "type": comment_user_type,
            },
        },
        "sender": {
            "id": sender_id,
            "login": "reviewer",
            "type": sender_type,
        },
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
    if step_summary is not None:
        env["GITHUB_STEP_SUMMARY"] = str(step_summary)
    return subprocess.run(
        [sys.executable, "-I", str(_SCRIPT_PATH)],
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
    assert set(triggers) == {"issue_comment", "workflow_dispatch"}
    assert triggers["issue_comment"] == {"types": ["created"]}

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
    assert "ubench-eval-comment-{0}" in concurrency["group"]
    assert "github.event.comment.id" in concurrency["group"]
    assert "ubench-eval-{0}-{1}-{2}" in concurrency["group"]

    job = workflow["jobs"]["ubench-eval"]
    assert job["name"] == "Record uBench Eval Request"
    assert job["timeout-minutes"] == 5
    job_if = job["if"]
    assert "github.repository == 'vllm-project/vllm-torchtpu'" in job_if
    assert "inputs.ref_type != 'pr'" in job_if
    assert "vars.UBENCH_EVAL_LIVE == 'true'" in job_if
    assert "inputs.ref_type == 'pr'" in job_if
    assert "vars.UBENCH_EVAL_PR_DISPATCH_LIVE == 'true'" in job_if
    assert "vars.UBENCH_EVAL_PR_COMMENTS_LIVE == 'true'" in job_if
    assert "github.event.issue.pull_request != null" in job_if
    assert "github.event.sender.type != 'Bot'" in job_if
    assert "github.event.comment.author_association" in job_if
    assert "contains(github.event.comment.body, '/ubench')" in job_if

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
    assert run_name == _EXPECTED_RUN_NAME_EXPRESSION
    assert "comment.body" not in run_name
    assert "comment.user" not in run_name
    assert "issue.title" not in run_name

    # Verify issue_comment title branch emits pure integer identifiers.
    comment_template = "uBench Eval | pr={0} | comment={1}"
    assert comment_template in run_name
    rendered_comment = comment_template.format(5035, 2987654321)
    comment_match = _COMMENT_RUN_NAME_WIRE_PATTERN.match(rendered_comment)
    assert comment_match is not None
    assert comment_match.groupdict() == {
        "pr_number": "5035",
        "comment_id": "2987654321",
    }

    # Verify workflow_dispatch title branch preserves legacy main/nightly
    # format and encodes both PR number and SHA40 for ref_type=pr.
    dispatch_template = "uBench Eval | config={0} | ref_type={1} | target_ref={2}"
    assert dispatch_template in run_name
    for config_id, ref_type, target_ref in (
        (_ALLOWLISTED_EVAL_ID, "main", "61fafa7"),
        (_ALLOWLISTED_EVAL_ID, "main", _OTHER_SHA40),
        (_ALLOWLISTED_EVAL_ID, "nightly", "20261210"),
        ("qwen3.5-35b-fp8-tp4-ep", "pr", f"5035@{_VALID_SHA40}"),
        (_ALLOWLISTED_EVAL_ID, "pr", f"5035@{_VALID_SHA40}"),
    ):
        rendered = dispatch_template.format(config_id, ref_type, target_ref)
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


@pytest.mark.parametrize(
    ("body", "expected_rc"),
    [
        # Exact trimmed single-line command forms.
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 0),
        (f"  /ubench\t{_ALLOWLISTED_EVAL_ID}   {_VALID_SHA40}  \r\n", 0),
        (f"\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\n", 0),
        # Surrounding prose, HTML comments, quotes, fences, or multiple lines.
        ("Can someone run /ubench on this PR?", 1),
        (f"Running eval:\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        (f"<!--\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\n-->", 1),
        (f"<!-- /ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40} -->", 1),
        (f"> quoted\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        (f"> /ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        (f"```\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\n```", 1),
        (f"~~~\n/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\n~~~", 1),
        (f"> quoted\u2028/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        (
            f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\n"
            f"/ubench {_ALLOWLISTED_EVAL_ID} {_OTHER_SHA40}",
            1,
        ),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}\nThanks!", 1),
        # Wrong command casing, arity, or non-ASCII whitespace.
        (f"/UBENCH {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        ("/ubench", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID}", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40} extra", 1),
        (f"/ubench\u00a0{_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}", 1),
        # Unallowlisted or malformed eval_id values.
        (f"/ubench totally-made-up {_VALID_SHA40}", 1),
        (f"/ubench qwen3.5-35b-fp8-tp4-ep {_VALID_SHA40}", 1),
        (f"/ubench $(id) {_VALID_SHA40}", 1),
        (f"/ubench `id` {_VALID_SHA40}", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID};id {_VALID_SHA40}", 1),
        # Invalid SHA40 values.
        (f"/ubench {_ALLOWLISTED_EVAL_ID} 61fafa7", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40[:-1]}", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40}a", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40.upper()}", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {'g' * 40}", 1),
        (f"/ubench {_ALLOWLISTED_EVAL_ID} {_VALID_SHA40};id", 1),
    ],
)
def test_ubench_eval_workflow_issue_comment_body_validation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    body: str,
    expected_rc: int,
) -> None:
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="issue_comment",
        payload=_make_issue_comment_payload(body=body),
        run_attempt="1",
    )
    assert rc == expected_rc, stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("payload_kwargs", "run_attempt", "expected_error"),
    [
        ({"include_pull_request": False}, "1", "only supported on pull requests"),
        ({"pull_request": "not-a-dict"}, "1", "only supported on pull requests"),
        ({"comment_user_type": "Bot"}, "1", "non-bot GitHub User"),
        ({"comment_user_type": "Organization"}, "1", "non-bot GitHub User"),
        ({"comment_user_id": 0}, "1", "non-bot GitHub User"),
        ({"sender_type": "Bot"}, "1", "Event sender must match"),
        ({"sender_id": 999999999}, "1", "Event sender must match"),
        ({"action": "edited"}, "1", "Only newly created PR comments"),
        ({"action": "deleted"}, "1", "Only newly created PR comments"),
        ({"pr_number": 0}, "1", "Invalid pull request number"),
        ({"pr_number": -5}, "1", "Invalid pull request number"),
        ({"pr_number": True}, "1", "Invalid pull request number"),
        ({"pr_number": "5035"}, "1", "Invalid pull request number"),
        ({"comment_id": 0}, "1", "Invalid comment id"),
        ({"comment_id": -1}, "1", "Invalid comment id"),
        ({"comment_id": True}, "1", "Invalid comment id"),
        ({"author_association": "NONE"}, "1", "OWNER, MEMBER, or COLLABORATOR"),
        ({"author_association": "CONTRIBUTOR"}, "1", "OWNER, MEMBER, or COLLABORATOR"),
        ({"author_association": None}, "1", "OWNER, MEMBER, or COLLABORATOR"),
        ({"body": None}, "1", "Comment body must be a string"),
        ({}, "2", "run_attempt must be 1"),
    ],
)
def test_ubench_eval_workflow_issue_comment_metadata_validation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
    payload_kwargs: dict[str, Any],
    run_attempt: str,
    expected_error: str,
) -> None:
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="issue_comment",
        payload=_make_issue_comment_payload(**payload_kwargs),
        run_attempt=run_attempt,
    )
    assert rc == 1
    assert expected_error in stderr
    assert "Traceback" not in stderr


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
    rc, _stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="pull_request",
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
    monkeypatch.setenv("GITHUB_EVENT_NAME", "issue_comment")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(malformed_path))
    monkeypatch.setenv("GITHUB_RUN_ID", "19482710421")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    with pytest.raises(SystemExit) as exc:
        ubench_eval_request.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Failed to read or parse GITHUB_EVENT_PATH JSON." in captured.err
    assert "Traceback" not in captured.err


def test_ubench_eval_workflow_ignores_cwd_stdlib_shadowing(
    tmp_path: pathlib.Path,
) -> None:
    calendar_dir = tmp_path / "calendar"
    calendar_dir.mkdir()
    (calendar_dir / "__init__.py").write_text(
        "raise RuntimeError('boom')", encoding="utf-8"
    )
    (tmp_path / "json.py").write_text("raise RuntimeError('boom')", encoding="utf-8")

    valid_nightly = _run_script_subprocess(
        tmp_path,
        event_name="workflow_dispatch",
        payload=_make_dispatch_payload(
            config_id=_ALLOWLISTED_EVAL_ID,
            ref_type="nightly",
            target_ref="20261210",
        ),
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
        cwd=tmp_path,
    )
    assert invalid_nightly.returncode == 1
    assert "must be a valid YYYYMMDD calendar date" in invalid_nightly.stderr
    assert "Traceback" not in invalid_nightly.stderr

    valid_comment = _run_script_subprocess(
        tmp_path,
        event_name="issue_comment",
        payload=_make_issue_comment_payload(),
        cwd=tmp_path,
    )
    assert valid_comment.returncode == 0, valid_comment.stderr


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


def test_ubench_eval_workflow_issue_comment_summary_never_echoes_untrusted_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    step_summary = tmp_path / "comment_summary.md"
    rc, stdout, stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="issue_comment",
        payload=_make_issue_comment_payload(),
        run_attempt="1",
        step_summary=step_summary,
    )
    assert rc == 0, stderr
    written = step_summary.read_text(encoding="utf-8")
    assert "## uBench Eval Request Recorded" in written
    assert "| Request ID | `gh-run-19482710421-1` |" in written
    assert "| Event | `issue_comment` |" in written
    assert "| Pull Request | `#5035` |" in written
    assert "| Comment ID | `2987654321` |" in written
    assert f"| Eval ID | `{_ALLOWLISTED_EVAL_ID}` |" in written
    assert f"| Commit SHA | `{_VALID_SHA40}` |" in written
    assert f"eval_id={_ALLOWLISTED_EVAL_ID}" in stdout

    internal_check = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "tools" / "check_internal_refs.py"),
            str(step_summary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert internal_check.returncode == 0, internal_check.stdout

    # Failing comment writes nothing to step summary and never echoes comment text.
    sentinel = tmp_path / "should_not_exist"
    untrusted_marker = "UNTRUSTED_COMMENT_MARKER_9911"
    failed_summary = tmp_path / "failed_summary.md"
    failed_rc, failed_stdout, failed_stderr = _run_main(
        monkeypatch,
        capsys,
        tmp_path,
        event_name="issue_comment",
        payload=_make_issue_comment_payload(
            body=f"/ubench bad$(touch {sentinel}) {untrusted_marker}"
        ),
        run_attempt="1",
        step_summary=failed_summary,
    )
    assert failed_rc == 1
    assert not sentinel.exists()
    assert not failed_summary.exists()
    assert untrusted_marker not in failed_stdout
    assert untrusted_marker not in failed_stderr
