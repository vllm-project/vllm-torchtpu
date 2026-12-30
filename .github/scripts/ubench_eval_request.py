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
"""Validate and record request-only uBench evaluation triggers."""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import NoReturn

# Shared allowlist across both workflow_dispatch (`config_id`) and PR comment
# (`/ubench <eval_id> <sha40>`) requests. Repo-manifest eval IDs such as
# `qwen3.5-35b-fp8-tp4-ep` will be added here and in `ubench-eval.yml` once the
# manifest recipe lands.
ALLOWED_EVAL_IDS = frozenset(
    {
        "qwen3_5_35b_a3b_fp8_eval",
    }
)
# Coarse zero-API pre-filter only (`MEMBER` includes read-only org members and
# `COLLABORATOR` includes read-only collaborators). The external uBench poller
# enforces strict write-access / maintainer authorization.
ALLOWED_COMMENT_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_POS_INT_STR_RE = re.compile(r"^[1-9][0-9]*$")
_MAIN_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_NIGHTLY_DATE_RE = re.compile(r"^[0-9]{8}$")
_PR_TARGET_REF_RE = re.compile(r"^([1-9][0-9]*)@([0-9a-f]{40})$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ValidatedRequest:
    request_id: str
    event_name: str
    summary_rows: tuple[tuple[str, str], ...]
    log_summary: str


def _fail(message: str) -> NoReturn:
    print(f"::error::{message}", file=sys.stderr)
    sys.exit(1)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_event() -> dict[str, object]:
    event_path_str = os.environ.get("GITHUB_EVENT_PATH", "")
    if not event_path_str:
        _fail("Missing GITHUB_EVENT_PATH.")
    event_path = pathlib.Path(event_path_str)
    try:
        raw = event_path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("Failed to read or parse GITHUB_EVENT_PATH JSON.")
    if not isinstance(payload, dict):
        _fail("GitHub event payload must be a JSON object.")
    return payload


def validate_workflow_dispatch(
    event: dict[str, object], request_id: str
) -> ValidatedRequest:
    inputs = event.get("inputs")
    if not isinstance(inputs, dict):
        _fail("Missing workflow_dispatch inputs object.")

    config_id = inputs.get("config_id")
    if not isinstance(config_id, str) or config_id not in ALLOWED_EVAL_IDS:
        _fail("Unsupported config_id.")

    ref_type = inputs.get("ref_type")
    if ref_type is None:
        ref_type = "nightly"
    target_ref = inputs.get("target_ref")
    if not isinstance(ref_type, str) or not isinstance(target_ref, str):
        _fail("Invalid workflow_dispatch ref_type or target_ref.")

    if ref_type == "main":
        if not _MAIN_SHA_RE.fullmatch(target_ref):
            _fail("For ref_type=main, target_ref must be 7-40 hex characters.")
    elif ref_type == "nightly":
        if not _NIGHTLY_DATE_RE.fullmatch(target_ref):
            _fail("For ref_type=nightly, target_ref must be YYYYMMDD.")
        try:
            datetime.datetime.strptime(target_ref, "%Y%m%d")
        except ValueError:
            _fail(
                "For ref_type=nightly, target_ref must be a valid "
                "YYYYMMDD calendar date."
            )
    elif ref_type == "pr":
        if not _PR_TARGET_REF_RE.fullmatch(target_ref):
            _fail(
                "For ref_type=pr, target_ref must be <pr_number>@<sha40> "
                "with a positive PR number and 40 lowercase hex characters."
            )
    else:
        _fail("Unsupported ref_type.")

    return ValidatedRequest(
        request_id=request_id,
        event_name="workflow_dispatch",
        summary_rows=(
            ("Request ID", request_id),
            ("Event", "workflow_dispatch"),
            ("Config", config_id),
            ("Ref Type", ref_type),
            ("Target Ref", target_ref),
        ),
        log_summary=(
            f"Validated uBench eval request: request_id={request_id} "
            f"event=workflow_dispatch config_id={config_id} "
            f"ref_type={ref_type} target_ref={target_ref}"
        ),
    )


def parse_ubench_command(body: str) -> tuple[str, str]:
    """Require the entire trimmed comment body to be `/ubench <eval_id> <sha40>`."""
    trimmed = body.strip(" \t\r\n")
    if not trimmed or "\n" in trimmed or "\r" in trimmed:
        _fail("Comment must be a single line matching '/ubench <eval_id> <sha40>'.")

    tokens = re.split(r"[ \t]+", trimmed)
    if len(tokens) != 3 or tokens[0] != "/ubench":
        _fail(
            "Comment must match exact format '/ubench <eval_id> <sha40>' "
            "with no surrounding text or extra arguments."
        )

    eval_id, sha40 = tokens[1], tokens[2]
    if eval_id not in ALLOWED_EVAL_IDS:
        _fail("Unsupported eval_id.")

    if not _SHA40_RE.fullmatch(sha40):
        _fail("Invalid commit SHA: must be a full 40-character lowercase hex SHA.")

    return eval_id, sha40


def validate_issue_comment(
    event: dict[str, object], request_id: str, run_attempt: int
) -> ValidatedRequest:
    if run_attempt != 1:
        _fail(
            "Re-runs are not supported for issue_comment requests "
            "(run_attempt must be 1)."
        )

    if event.get("action") != "created":
        _fail("Only newly created PR comments are supported.")

    issue = event.get("issue")
    if not isinstance(issue, dict):
        _fail("Missing issue object in event payload.")
    if not isinstance(issue.get("pull_request"), dict):
        _fail("Comments are only supported on pull requests.")
    pr_number = issue.get("number")
    if not _is_positive_int(pr_number):
        _fail("Invalid pull request number.")

    comment = event.get("comment")
    if not isinstance(comment, dict):
        _fail("Missing comment object in event payload.")
    comment_id = comment.get("id")
    if not _is_positive_int(comment_id):
        _fail("Invalid comment id.")

    author_association = comment.get("author_association")
    if (
        not isinstance(author_association, str)
        or author_association not in ALLOWED_COMMENT_ASSOCIATIONS
    ):
        _fail(
            "Comment author must have OWNER, MEMBER, or COLLABORATOR "
            "repository association."
        )

    comment_user = comment.get("user")
    if not isinstance(comment_user, dict):
        _fail("Missing comment user object.")
    comment_user_id = comment_user.get("id")
    if comment_user.get("type") != "User" or not _is_positive_int(comment_user_id):
        _fail("Comment author must be a non-bot GitHub User.")

    sender = event.get("sender")
    if not isinstance(sender, dict):
        _fail("Missing sender object in event payload.")
    sender_id = sender.get("id")
    if (
        sender.get("type") != "User"
        or not _is_positive_int(sender_id)
        or sender_id != comment_user_id
    ):
        _fail("Event sender must match a non-bot GitHub User.")

    body = comment.get("body")
    if not isinstance(body, str):
        _fail("Comment body must be a string.")

    eval_id, sha40 = parse_ubench_command(body)

    return ValidatedRequest(
        request_id=request_id,
        event_name="issue_comment",
        summary_rows=(
            ("Request ID", request_id),
            ("Event", "issue_comment"),
            ("Pull Request", f"#{pr_number}"),
            ("Comment ID", str(comment_id)),
            ("Eval ID", eval_id),
            ("Commit SHA", sha40),
        ),
        log_summary=(
            f"Validated uBench eval request: request_id={request_id} "
            f"event=issue_comment pr={pr_number} comment={comment_id} "
            f"eval_id={eval_id} sha={sha40}"
        ),
    )


def write_step_summary(validated: ValidatedRequest) -> None:
    summary_path_str = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if not summary_path_str:
        return
    lines = [
        "## uBench Eval Request Recorded",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
    ]
    for field, value in validated.summary_rows:
        lines.append(f"| {field} | `{value}` |")
    lines.extend(
        [
            "",
            "An external uBench poller watches completed successful runs of "
            "this workflow and runs the allowlisted evaluation recipe "
            "asynchronously.",
            "",
        ]
    )
    with pathlib.Path(summary_path_str).open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not _POS_INT_STR_RE.fullmatch(run_id):
        _fail("Invalid GitHub run_id.")

    run_attempt_str = os.environ.get("GITHUB_RUN_ATTEMPT", "")
    if not _POS_INT_STR_RE.fullmatch(run_attempt_str):
        _fail("Invalid GitHub run_attempt.")

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event = load_event()
    request_id = f"gh-run-{run_id}-{run_attempt_str}"

    if event_name == "workflow_dispatch":
        validated = validate_workflow_dispatch(event, request_id)
    elif event_name == "issue_comment":
        validated = validate_issue_comment(event, request_id, int(run_attempt_str))
    else:
        _fail("Unsupported GitHub event.")

    print(validated.log_summary)
    write_step_summary(validated)


if __name__ == "__main__":
    main()
