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
"""Validate and render a verdict-only Markdown summary for uBench eval runs.

Reads a public evaluation summary JSON payload, enforces strict schema and URL
allowlist validation at the boundary, strips any numeric scores so only 4-state
verdicts render in GitHub Actions Job Summaries, and exits 0 only on ``PASS``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import string
import sys
import urllib.parse
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

SUPPORTED_SCHEMA_VERSION = "1.0"
ALLOWED_LINK_SCHEME = "https"
ALLOWED_LINK_NETLOC = "github.com"
ALLOWED_LINK_PATH_PREFIX = "/vllm-project/vllm-torchtpu/"
IN_PROGRESS_STATUSES = frozenset({"PENDING", "QUEUED", "RUNNING"})

_FORBIDDEN_URL_CHARS = frozenset({"\\", "(", ")", "[", "]", "<", ">", '"', "'"})
_ASCII_PUNCT_RE = re.compile(f"([{re.escape(string.punctuation)}])")


class EvalStatus(StrEnum):
    """Terminal 4-state verdict for a public evaluation summary."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_GATED = "NOT_GATED"
    ERROR = "ERROR"

    @property
    def is_green(self) -> bool:
        """Return True only for a passing verdict."""
        return self is EvalStatus.PASS


class SummaryValidationError(ValueError):
    """Boundary validation error carrying a safe, non-echoing public message."""

    def __init__(self, error_code: str, public_message: str) -> None:
        super().__init__(public_message)
        self.error_code = error_code
        self.public_message = public_message


@dataclass(frozen=True)
class PublicLink:
    """Allowlisted public link shown in the job summary."""

    label: str
    url: str


@dataclass(frozen=True)
class PublicEvalSummary:
    """Validated verdict-only evaluation summary.

    Numeric scores are intentionally omitted from this type so score values
    cannot reach Markdown rendering by construction.
    """

    schema_version: str
    overall_status: EvalStatus
    accuracy_status: EvalStatus
    speed_status: EvalStatus
    run_id: str
    config_id: str
    generated_at: str
    commit_sha: str | None = None
    image_digest: str | None = None
    hardware_family: str | None = None
    redacted_hardware: bool | None = None
    public_links: tuple[PublicLink, ...] = ()
    error_code: str | None = None

    @property
    def exit_code(self) -> int:
        """Exit 0 strictly on PASS; exit 1 for FAIL, NOT_GATED, and ERROR."""
        return 0 if self.overall_status.is_green else 1


def is_allowed_public_url(url: str) -> bool:
    """Return True iff ``url`` is an HTTPS link under vllm-project/vllm-torchtpu."""
    if not isinstance(url, str) or not url:
        return False
    if any(ch.isspace() or ord(ch) < 0x20 or ch in _FORBIDDEN_URL_CHARS for ch in url):
        return False

    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != ALLOWED_LINK_SCHEME:
        return False
    if parsed.netloc != ALLOWED_LINK_NETLOC:
        return False
    if not parsed.path.startswith(ALLOWED_LINK_PATH_PREFIX):
        return False
    if len(parsed.path) <= len(ALLOWED_LINK_PATH_PREFIX):
        return False

    unquoted_path = urllib.parse.unquote(parsed.path)
    if (
        "\\" in unquoted_path
        or "//" in unquoted_path
        or not unquoted_path.startswith(ALLOWED_LINK_PATH_PREFIX)
    ):
        return False
    segments = unquoted_path.split("/")
    return ".." not in segments and "." not in segments


def _require_non_empty_str(payload: dict[str, object], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            f"Missing or empty required string field: {field}.",
        )
    return value.strip()


def _optional_str(payload: dict[str, object], field: str) -> str | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            f"Expected string or null for field: {field}.",
        )
    stripped = value.strip()
    return stripped or None


def _optional_bool(payload: dict[str, object], field: str) -> bool | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            f"Expected boolean or null for field: {field}.",
        )
    return value


def _parse_status(payload: dict[str, object], field: str) -> EvalStatus:
    raw = payload.get(field)
    if not isinstance(raw, str):
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            f"Missing or invalid status field: {field}.",
        )
    try:
        return EvalStatus(raw)
    except ValueError as exc:
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            f"Unsupported status value in field: {field}.",
        ) from exc


def _parse_public_links(payload: dict[str, object]) -> tuple[PublicLink, ...]:
    if "public_links" not in payload:
        return ()
    raw_links = payload["public_links"]
    if not isinstance(raw_links, list):
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            "Field public_links must be a list.",
        )

    links: list[PublicLink] = []
    for item in raw_links:
        if not isinstance(item, dict):
            raise SummaryValidationError(
                "SCHEMA_VALIDATION_ERROR",
                "Each entry in public_links must be an object.",
            )
        label = item.get("label")
        url = item.get("url")
        if not isinstance(label, str) or not label.strip():
            raise SummaryValidationError(
                "SCHEMA_VALIDATION_ERROR",
                "Each public_links entry requires a non-empty string label.",
            )
        if not isinstance(url, str) or not is_allowed_public_url(url):
            raise SummaryValidationError(
                "DISALLOWED_PUBLIC_LINK",
                "Disallowed URL in public_links.",
            )
        links.append(PublicLink(label=label.strip(), url=url))
    return tuple(links)


def parse_summary(payload: object) -> PublicEvalSummary:
    """Validate raw decoded JSON into a verdict-only ``PublicEvalSummary``."""
    if not isinstance(payload, dict):
        raise SummaryValidationError(
            "MALFORMED_JSON",
            "Summary JSON root must be an object.",
        )

    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, str)
        or schema_version != SUPPORTED_SCHEMA_VERSION
    ):
        raise SummaryValidationError(
            "UNSUPPORTED_SCHEMA_VERSION",
            f"Unsupported schema_version (expected {SUPPORTED_SCHEMA_VERSION}).",
        )

    # Validate shape of scores if present, then discard so values never render.
    if (
        "scores" in payload
        and payload["scores"] is not None
        and not isinstance(payload["scores"], dict)
    ):
        raise SummaryValidationError(
            "SCHEMA_VALIDATION_ERROR",
            "Field scores must be an object when present.",
        )

    overall_status = _parse_status(payload, "overall_status")
    accuracy_status = _parse_status(payload, "accuracy_status")
    speed_status = _parse_status(payload, "speed_status")
    if overall_status is EvalStatus.PASS:
        sub_statuses = (accuracy_status, speed_status)
        if (
            EvalStatus.FAIL in sub_statuses
            or EvalStatus.ERROR in sub_statuses
            or EvalStatus.PASS not in sub_statuses
        ):
            raise SummaryValidationError(
                "INCONSISTENT_STATUS",
                (
                    "PASS verdict requires at least one PASS sub-status and no "
                    "FAIL or ERROR sub-status."
                ),
            )

    return PublicEvalSummary(
        schema_version=schema_version,
        overall_status=overall_status,
        accuracy_status=accuracy_status,
        speed_status=speed_status,
        run_id=_require_non_empty_str(payload, "run_id"),
        config_id=_require_non_empty_str(payload, "config_id"),
        generated_at=_require_non_empty_str(payload, "generated_at"),
        commit_sha=_optional_str(payload, "commit_sha"),
        image_digest=_optional_str(payload, "image_digest"),
        hardware_family=_optional_str(payload, "hardware_family"),
        redacted_hardware=_optional_bool(payload, "redacted_hardware"),
        public_links=_parse_public_links(payload),
        error_code=_optional_str(payload, "error_code"),
    )


def load_summary_file(path: pathlib.Path) -> PublicEvalSummary:
    """Read and validate a public evaluation summary JSON file."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SummaryValidationError(
            "MISSING_SUMMARY",
            "Evaluation summary file is missing or unreadable.",
        ) from exc

    try:
        payload = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise SummaryValidationError(
            "MALFORMED_JSON",
            "Evaluation summary file contains malformed JSON.",
        ) from exc

    return parse_summary(payload)


def is_in_progress_file(path: pathlib.Path) -> bool:
    """Return True iff ``path`` is a v1.0 JSON payload with an in-progress status."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ):
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        return False
    status = payload.get("overall_status")
    return isinstance(status, str) and status in IN_PROGRESS_STATUSES


def make_error_summary(
    *,
    run_id: str = "unknown",
    config_id: str = "unknown",
    error_code: str,
    generated_at: str = "n/a",
) -> PublicEvalSummary:
    """Construct a fail-closed ERROR summary for missing/invalid/timed-out runs."""
    return PublicEvalSummary(
        schema_version=SUPPORTED_SCHEMA_VERSION,
        overall_status=EvalStatus.ERROR,
        accuracy_status=EvalStatus.ERROR,
        speed_status=EvalStatus.ERROR,
        run_id=run_id.strip() or "unknown",
        config_id=config_id.strip() or "unknown",
        generated_at=generated_at,
        error_code=error_code,
    )


def _sanitize_cell(value: str) -> str:
    collapsed = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    return collapsed.replace("|", "\\|").replace("`", "'")


def _format_code_cell(value: str | None) -> str:
    if value is None:
        return "n/a"
    return f"`{_sanitize_cell(value)}`"


def _sanitize_link_label(label: str) -> str:
    collapsed = " ".join(label.replace("\r", " ").replace("\n", " ").split())
    return _ASCII_PUNCT_RE.sub(r"\\\1", collapsed)


def render_markdown(
    summary: PublicEvalSummary,
    *,
    detail: str | None = None,
) -> str:
    """Render a verdict-only GitHub Actions Markdown Job Summary."""
    hardware_family = (
        summary.hardware_family if summary.redacted_hardware is True else None
    )
    lines = [
        "## uBench Eval Summary",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Overall | **{summary.overall_status.value}** |",
        f"| Accuracy | {summary.accuracy_status.value} |",
        f"| Speed | {summary.speed_status.value} |",
        f"| Config | {_format_code_cell(summary.config_id)} |",
        f"| Run ID | {_format_code_cell(summary.run_id)} |",
        f"| Commit | {_format_code_cell(summary.commit_sha)} |",
        f"| Image Digest | {_format_code_cell(summary.image_digest)} |",
        f"| Hardware Family | {_format_code_cell(hardware_family)} |",
        f"| Generated At | {_format_code_cell(summary.generated_at)} |",
    ]
    if summary.error_code is not None:
        lines.append(f"| Error Code | {_format_code_cell(summary.error_code)} |")

    if detail:
        lines.extend(["", f"> Error: {_sanitize_cell(detail)}"])

    if summary.public_links:
        lines.extend(["", "### Links", ""])
        for link in summary.public_links:
            safe_label = _sanitize_link_label(link.label)
            lines.append(f"- [{safe_label}]({link.url})")

    lines.append("")
    return "\n".join(lines)


def _append_step_summary(path: pathlib.Path, markdown: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.exists() and path.stat().st_size > 0:
        existing = path.read_bytes()
        if not existing.endswith(b"\n"):
            prefix = "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(prefix + markdown)


def _resolve_step_summary_path(cli_path: pathlib.Path | None) -> pathlib.Path | None:
    if cli_path is not None:
        return cli_path
    env_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    return pathlib.Path(env_path) if env_path else None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for formatting and gating on a uBench eval summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-json",
        type=pathlib.Path,
        default=None,
        help="Path to public_eval_summary.json.",
    )
    parser.add_argument(
        "--step-summary",
        type=pathlib.Path,
        default=None,
        help="Output path for Markdown summary (defaults to $GITHUB_STEP_SUMMARY).",
    )
    parser.add_argument(
        "--timeout",
        action="store_true",
        help="Emit a deterministic ERROR verdict for a polling timeout.",
    )
    parser.add_argument(
        "--timeout-minutes",
        type=int,
        default=None,
        help="Optional timeout budget in minutes to note in timeout mode.",
    )
    parser.add_argument(
        "--run-id",
        default="unknown",
        help="Fallback run_id when the summary is missing, invalid, or timed out.",
    )
    parser.add_argument(
        "--config-id",
        default=None,
        help=(
            "Expected config_id to verify against the summary payload and use as "
            "the fallback config_id when the summary is missing, invalid, or timed out."
        ),
    )
    parser.add_argument(
        "--is-in-progress",
        action="store_true",
        help=(
            "Return 0 if --summary-json has a non-terminal in-progress status, "
            "else 1 without writing a summary."
        ),
    )
    args = parser.parse_args(argv)

    if args.is_in_progress:
        if args.summary_json is None:
            return 1
        return 0 if is_in_progress_file(args.summary_json) else 1

    expected_config_id = (
        args.config_id.strip()
        if isinstance(args.config_id, str) and args.config_id.strip()
        else None
    )
    fallback_config_id = expected_config_id or "unknown"

    detail: str | None = None
    if args.timeout:
        summary = make_error_summary(
            run_id=args.run_id,
            config_id=fallback_config_id,
            error_code="POLL_TIMEOUT",
        )
        if args.timeout_minutes is not None:
            detail = (
                "Evaluation summary did not reach a terminal state within "
                f"the {args.timeout_minutes}-minute poll budget."
            )
        else:
            detail = (
                "Evaluation summary did not reach a terminal state before "
                "the poll budget expired."
            )
    elif args.summary_json is None:
        summary = make_error_summary(
            run_id=args.run_id,
            config_id=fallback_config_id,
            error_code="MISSING_SUMMARY",
        )
        detail = "Evaluation summary path was not provided."
    else:
        try:
            summary = load_summary_file(args.summary_json)
        except SummaryValidationError as exc:
            summary = make_error_summary(
                run_id=args.run_id,
                config_id=fallback_config_id,
                error_code=exc.error_code,
            )
            detail = exc.public_message
        else:
            if (
                expected_config_id is not None
                and summary.config_id != expected_config_id
            ):
                summary = make_error_summary(
                    run_id=args.run_id,
                    config_id=expected_config_id,
                    error_code="CONFIG_MISMATCH",
                )
                detail = (
                    "Evaluation summary config_id does not match the requested config."
                )

    markdown = render_markdown(summary, detail=detail)
    sys.stdout.write(markdown)

    step_summary_path = _resolve_step_summary_path(args.step_summary)
    if step_summary_path is not None:
        _append_step_summary(step_summary_path, markdown)

    return summary.exit_code


if __name__ == "__main__":
    sys.exit(main())
