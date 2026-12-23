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
"""`/ci` (`precheck`, `run`, `merge`, `cancel`, `help`) and PR CI info handler."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

VALID_SUBCOMMANDS = ("precheck", "run", "merge", "cancel", "help")
EXTRAS_SUBCOMMANDS = {"run", "merge"}
RUN_EXTRAS = ("functional", "perf-eval", "perf-full", "all")
MERGE_EXTRAS = ("functional", "perf-eval", "perf-full", "all", "precheck-only")
# Backward-compatible extras kept accepted on the wire (e.g. for muscle memory
# or un-rebased PR branches whose bootstrap.py predates `all`).
COMPAT_EXTRAS = ("nightly-suite",)
WRITE_ROLES = {"write", "maintain", "admin"}
INFO_MARKER = "<!-- torchtpu-ci-info -->"
MQ_STATUS_MARKER = "<!-- torchtpu-mq-status -->"
_BOT_LOGIN = "github-actions[bot]"
_MQ_MERGED_REASONS = {"MERGE", "ALREADY_MERGED"}
_MQ_QUIET_REASONS = {"MANUAL", "QUEUE_CLEARED"}
_MQ_REASON_LABELS = {
    "CI_FAILURE": "CI failed",
    "CI_TIMEOUT": "CI timed out",
    "MERGE_CONFLICT": "merge conflict with the target branch",
    "BRANCH_PROTECTIONS": "branch protection requirements were no longer met",
    "GIT_TREE_INVALID": "GitHub could not construct the merge tree",
    "INVALID_MERGE_COMMIT": "GitHub could not construct the merge commit",
    "ROLL_BACK": "queue entry was rolled back",
}
_MAX_FAILED_JOBS_SHOWN = 10
EXPECTED_PR_WORKFLOWS = (
    (".github/workflows/pre-commit.yml", "pre-commit"),
    (".github/workflows/pr-text.yml", "PR Text"),
)
HELP_TEXT = (
    "- **`/ci precheck`**: re-run all non-TPU checks "
    "(pre-commit, type check, CPU tests, wheel builds).\n"
    "- **`/ci run`**: run the TPU tests now. Optionally combine extras:\n"
    "  - `functional`: full nightly functional TPU suite (no perf)\n"
    "  - `perf-eval`: light perf/eval lane\n"
    "  - `perf-full`: full perf/eval lane (light + heavy)\n"
    "  - `all`: everything (`functional` + `perf-full`, ~3–4h of TPU; "
    "alias: `nightly-suite`)\n"
    "  e.g. `/ci run perf-eval`, `/ci run functional perf-eval`, `/ci run all`.\n"
    "- **`/ci merge`**: queue for merge once approved and green (same as the "
    "**Merge when ready** button on the PR page). The merge queue runs the TPU "
    "suite on top of latest `main` before merging. Optionally add `functional`, "
    "`perf-eval`, `perf-full`, or `all`, e.g. `/ci merge perf-eval`.\n"
    "- **`/ci merge precheck-only`**: queue for merge with prechecks only "
    "(no TPU; not allowed on `releases/*`).\n"
    "- **`/ci cancel`**: stop this PR's running builds, take it out of the "
    "merge queue, and turn off auto-merge.\n"
    "- **`/ci help`**: show this list of commands.\n\n"
    "All `/ci` commands except `help` require write access (for fork PRs, a "
    "reviewer runs them for you). On PRs targeting branches other than `main` "
    "and `releases/*`, pushes run only GitHub Actions pre-commit; Buildkite "
    "builds (CPU tests, wheels, TPU) start only when someone comments "
    "`/ci precheck` or `/ci run`."
)
BUILDKITE_BUILDS_URL = (
    "https://api.buildkite.com/v2/organizations/vllm/pipelines/vllm-torchtpu-ci/builds"
)
# Until cutover (repo variable CI_COMMANDS_LIVE=true), /ci answers only PRs based
# on the canary branch, and their builds go to the canary pipeline.
CANARY_BASE = "mq-canary"
CANARY_BUILDS_URL = (
    "https://api.buildkite.com/v2/organizations/vllm/pipelines/"
    "vllm-torchtpu-ci-mq-canary/builds"
)
GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"
_AUTO_MERGE_MUTATION = (
    "mutation($id: ID!) { "
    "enablePullRequestAutoMerge(input: {pullRequestId: $id, mergeMethod: SQUASH}) "
    "{ pullRequest { number } } }"
)
_MERGE_STATE_QUERY = (
    "query($id: ID!) { node(id: $id) { ... on PullRequest { "
    "isInMergeQueue autoMergeRequest { enabledAt } } } }"
)
_DEQUEUE_MUTATION = (
    "mutation($id: ID!) { dequeuePullRequest(input: {id: $id}) "
    "{ mergeQueueEntry { state } } }"
)
_DISABLE_AUTO_MERGE_MUTATION = (
    "mutation($id: ID!) { disablePullRequestAutoMerge(input: {pullRequestId: $id}) "
    "{ pullRequest { number } } }"
)
_CI_LINE_RE = re.compile(r"^/ci(?:\s|$)")
# Kept in sync with `_RELEASE_BRANCH_RE` in `.buildkite/scripts/bootstrap.py`
# and `RELEASE_BRANCH_REGEX` in `.buildkite/release/lib.sh`.
_RELEASE_BRANCH_RE = re.compile(
    r"^releases/v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
)


def find_ci_line(body: str) -> str | None:
    """Return the first non-quoted, non-fenced line starting with `/ci`."""
    in_fence = False
    for raw in body.splitlines():
        s = raw.strip()
        if s.startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and not s.startswith(">") and _CI_LINE_RE.match(s):
            return s
    return None


def parse_ci_line(line: str) -> tuple[str | None, list[str] | None, str | None]:
    """Parse `/ci precheck|run|merge|cancel|help`."""
    tokens = line.split()
    if len(tokens) < 2:
        return (
            None,
            None,
            "Missing `/ci` subcommand. Comment `/ci help` to list valid commands.",
        )
    subcmd = tokens[1]
    if subcmd not in VALID_SUBCOMMANDS:
        return (
            None,
            None,
            "Unknown `/ci` subcommand. Comment `/ci help` to list valid commands.",
        )
    if subcmd not in EXTRAS_SUBCOMMANDS:
        if len(tokens) > 2:
            return (
                None,
                None,
                f"`/ci {subcmd}` takes no extra arguments. "
                "Comment `/ci help` to list valid commands.",
            )
        return subcmd, [], None
    allowed = MERGE_EXTRAS if subcmd == "merge" else RUN_EXTRAS
    accepted = (*allowed, *COMPAT_EXTRAS)
    for extra in tokens[2:]:
        if extra not in accepted:
            valid_list = ", ".join(f"`{e}`" for e in allowed)
            return (
                None,
                None,
                f"Unknown `/ci {subcmd}` extra. "
                f"Valid extras: {valid_list} (see `/ci help`).",
            )
    extras = [e for e in accepted if e in tokens[2:]]
    if "precheck-only" in extras and len(extras) > 1:
        return (
            None,
            None,
            "`precheck-only` can't be combined with other extras.",
        )
    return subcmd, extras, None


def _api_json(
    url: str, token: str, *, method: str = "GET", payload: dict[str, Any] | None = None
) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": "vllm-torchtpu-ci-command",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if raw else {}


def _base_ref(pr: dict[str, Any]) -> str:
    return (pr.get("base") or {}).get("ref") or ""


def _builds_url_for_base(base_ref: str) -> str:
    return CANARY_BUILDS_URL if base_ref == CANARY_BASE else BUILDKITE_BUILDS_URL


def _builds_url(pr: dict[str, Any]) -> str:
    return _builds_url_for_base(_base_ref(pr))


def _is_inert(repo: str, pr_number: int, gh_token: str, *, live: bool) -> bool:
    """Before cutover, ignore every PR that isn't based on the canary branch."""
    if live:
        return False
    pr = _api_json(f"https://api.github.com/repos/{repo}/pulls/{pr_number}", gh_token)
    return _base_ref(pr) != CANARY_BASE


def _err_summary(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    return str(exc) or exc.__class__.__name__


def has_write_access(repo: str, author: str, gh_token: str) -> bool:
    quoted = urllib.parse.quote(author, safe="")
    url = f"https://api.github.com/repos/{repo}/collaborators/{quoted}/permission"
    try:
        data = _api_json(url, gh_token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    return bool({data.get("permission"), data.get("role_name")} & WRITE_ROLES)


def _trigger_build(
    pr: dict[str, Any],
    repo: str,
    pr_number: int,
    message: str,
    env: dict[str, str],
    bk_token: str,
    gh_token: str = "",
) -> dict[str, Any]:
    if not bk_token:
        raise RuntimeError("BUILDKITE_API_TOKEN is required to trigger builds")
    head = pr["head"]
    head_repo = head.get("repo") or {}
    is_fork = bool(head_repo.get("full_name") and head_repo["full_name"] != repo)
    branch = head.get("label") or head["ref"] if is_fork else head["ref"]
    payload: dict[str, Any] = {
        "commit": head["sha"],
        "branch": branch,
        "message": message,
        "ignore_pipeline_branch_filters": True,
        "pull_request_id": pr_number,
        "pull_request_base_branch": _base_ref(pr) or "main",
        "env": env,
    }
    commit_author_name, commit_author_email = "", ""
    if gh_token:
        try:
            commit_data = _api_json(
                f"https://api.github.com/repos/{repo}/commits/{head['sha']}",
                gh_token,
            )
            c_author = (commit_data.get("commit") or {}).get("author") or {}
            commit_author_name = (c_author.get("name") or "").strip()
            commit_author_email = (c_author.get("email") or "").strip()
        except Exception as exc:
            print(
                f"WARNING: commit author lookup failed ({_err_summary(exc)})",
                file=sys.stderr,
            )
    pr_author = ((pr.get("user") or {}).get("login") or "").strip()
    author_name = commit_author_name or pr_author
    author_email = commit_author_email or (
        f"{pr_author.lower()}@users.noreply.github.com" if pr_author else ""
    )
    if author_name or author_email:
        payload["author"] = {"name": author_name, "email": author_email}
    # No pull_request_labels: /ci builds take extras only from CI_EXTRAS.
    if is_fork and head_repo.get("clone_url"):
        payload["pull_request_repository"] = head_repo["clone_url"]
    return _api_json(_builds_url(pr), bk_token, method="POST", payload=payload)


def _run_pr_actions_prechecks(
    repo: str, head_sha: str, gh_token: str
) -> tuple[list[str], bool]:
    """Approve or re-run `pull_request` Actions runs on `head_sha`."""
    sha7 = head_sha[:7]
    runs_base = f"https://api.github.com/repos/{repo}/actions/runs"
    try:
        data = _api_json(f"{runs_base}?head_sha={head_sha}&per_page=100", gh_token)
    except Exception as exc:
        return [f"GitHub Actions lookup failed ({_err_summary(exc)})"], False

    latest: dict[str, dict[str, Any]] = {}
    for run in data.get("workflow_runs") or []:
        if run.get("event") != "pull_request":
            continue
        key = run.get("path") or run.get("name") or str(run["id"])
        if key not in latest or int(run["id"]) > int(latest[key]["id"]):
            latest[key] = run

    targets: list[tuple[str, dict[str, Any] | None]] = []
    seen_ids: set[int] = set()
    for wf_path, wf_name in EXPECTED_PR_WORKFLOWS:
        run = latest.get(wf_path) or latest.get(wf_name)
        if run is not None:
            seen_ids.add(int(run["id"]))
        targets.append((wf_name, run))
    for run in latest.values():
        if int(run["id"]) not in seen_ids:
            targets.append((run.get("name") or run.get("path") or "workflow", run))

    notes: list[str] = []
    all_ok = True
    for wf_name, run in targets:
        if run is None:
            all_ok = False
            notes.append(
                f"{wf_name} has no run for `{sha7}`; push or reopen to trigger it"
            )
            continue
        name = run.get("name") or wf_name
        run_id, url = run["id"], run.get("html_url", "")
        status, conclusion = run.get("status"), run.get("conclusion")
        if status == "action_required" or conclusion == "action_required":
            try:
                _api_json(f"{runs_base}/{run_id}/approve", gh_token, method="POST")
                notes.append(f"{name} approved ({url})")
            except Exception as exc:
                all_ok = False
                notes.append(
                    f"{name} could not be approved ({_err_summary(exc)}; "
                    f"click **Approve and run** on the GitHub PR page: {url})"
                )
        elif status == "completed":
            try:
                _api_json(f"{runs_base}/{run_id}/rerun", gh_token, method="POST")
                notes.append(f"{name} re-run ({url})")
            except Exception as exc:
                all_ok = False
                notes.append(f"{name} re-run failed ({_err_summary(exc)}: {url})")
        else:
            notes.append(f"{name} already {status} ({url})")
    return notes, all_ok


def _cancel_pr_builds(
    pr: dict[str, Any], repo: str, pr_number: int, bk_token: str
) -> list[int]:
    if not bk_token:
        raise RuntimeError("BUILDKITE_API_TOKEN is required to cancel builds")
    head = pr["head"]
    head_repo = head.get("repo") or {}
    is_fork = bool(head_repo.get("full_name") and head_repo["full_name"] != repo)
    target_branch = head.get("label") if is_fork else head.get("ref")
    base_ref = _base_ref(pr) or "main"
    query = "state[]=scheduled&state[]=running&state[]=failing&per_page=100"
    builds_url = _builds_url(pr)
    builds = _api_json(f"{builds_url}?{query}", bk_token)
    cancelled: list[int] = []
    for b in builds:
        b_branch = b.get("branch") or ""
        if b_branch.startswith("gh-readonly-queue/") or b.get("merge_queue"):
            continue
        pr_id = str((b.get("pull_request") or {}).get("id") or "")
        same_branch = (
            bool(target_branch)
            and target_branch != base_ref
            and not target_branch.startswith("releases/")
            and b_branch == target_branch
        )
        if pr_id == str(pr_number) or b.get("commit") == head["sha"] or same_branch:
            num = int(b["number"])
            try:
                _api_json(f"{builds_url}/{num}/cancel", bk_token, method="PUT")
                cancelled.append(num)
            except urllib.error.HTTPError as exc:
                if exc.code != 422:
                    raise
    return sorted(cancelled)


def _leave_merge(pr: dict[str, Any], gh_token: str) -> list[str]:
    """Take the PR out of the merge queue and turn off auto-merge; say what was done."""

    def gql(query: str) -> dict[str, Any]:
        data = _api_json(
            GITHUB_GRAPHQL_URL,
            gh_token,
            method="POST",
            payload={"query": query, "variables": {"id": pr["node_id"]}},
        )
        if data.get("errors"):
            raise RuntimeError(data["errors"][0].get("message", "GraphQL error"))
        return (data.get("data") or {}).get("node") or {}

    done: list[str] = []
    state = gql(_MERGE_STATE_QUERY)
    if state.get("isInMergeQueue"):
        gql(_DEQUEUE_MUTATION)
        done.append(
            "Took the PR out of the merge queue (its queue build is cancelled)."
        )
        state = gql(_MERGE_STATE_QUERY)
    if state.get("autoMergeRequest"):
        gql(_DISABLE_AUTO_MERGE_MUTATION)
        done.append("Turned off auto-merge.")
    return done


def handle_pr_info(
    repo: str,
    pr_number: int,
    author: str,
    gh_token: str,
    *,
    draft: bool = False,
    is_bot: bool = False,
    base_ref: str = "",
    live: bool = True,
) -> str | None:
    """Post the one-time CI info comment on non-draft, non-bot PRs."""
    if draft or is_bot or author.endswith("[bot]"):
        return None
    if _is_inert(repo, pr_number, gh_token, live=live):
        return None
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    page = 1
    while True:
        items = _api_json(f"{comments_url}?per_page=100&page={page}", gh_token)
        if any(INFO_MARKER in (c.get("body") or "") for c in items):
            return None
        if len(items) < 100:
            break
        page += 1
    if not base_ref:
        pr = _api_json(
            f"https://api.github.com/repos/{repo}/pulls/{pr_number}", gh_token
        )
        base_ref = _base_ref(pr)
    can_write = has_write_access(repo, author, gh_token)
    if base_ref in ("main", CANARY_BASE, ""):
        scope = "on `main`"
        if can_write:
            guidance = (
                "- **On push (prechecks only):** runs pre-commit, type check, CPU "
                "tests, and wheel builds (no TPU). Comment `/ci precheck` to re-run "
                "them.\n"
                "- **To merge:** once approved and green, click **Merge when ready** "
                "or comment `/ci merge`. The merge queue runs the TPU suite on top "
                "of latest `main` and merges automatically.\n"
                "  - Extra suites in the queue: `/ci merge perf-eval`, "
                "`/ci merge functional`, `/ci merge perf-full`, or "
                "`/ci merge all` (~3–4h TPU).\n"
                "- **TPU tests before merging:** comment `/ci run` (optionally combine "
                "`functional`, `perf-eval`, `perf-full`, or `all`).\n"
                "- **Control & help:** `/ci cancel` stops running builds and leaves "
                "the merge queue; `/ci help` lists all commands."
            )
        else:
            guidance = (
                "- **Fork PRs don't build on push:** you don't have write access, "
                "so a reviewer needs to run `/ci` commands for you (`/ci help` is "
                "open to anyone):\n"
                "  - **`/ci precheck`**: run non-TPU checks (pre-commit, type check, "
                "CPU tests, wheel builds).\n"
                "  - **`/ci run`**: run the TPU tests now (optionally combine "
                "`functional`, `perf-eval`, `perf-full`, or `all`).\n"
                "  - **`/ci merge`**: queue for merge once approved and green (same "
                "as **Merge when ready**; the merge queue runs the TPU suite on top "
                "of latest `main` before merging). Optionally add `functional`, "
                "`perf-eval`, `perf-full`, or `all`.\n"
                "  - **`/ci cancel`**: stop running builds and leave the merge queue."
            )
    elif _RELEASE_BRANCH_RE.match(base_ref):
        scope = "on `releases/vX.Y.Z`"
        if can_write:
            guidance = (
                "- **On push:** release PRs still run TPU tests automatically (no "
                "merge queue on `releases/vX.Y.Z`).\n"
                "- **On-demand commands:** `/ci precheck` (non-TPU checks only), "
                "`/ci run` (optionally combine `functional`, `perf-eval`, "
                "`perf-full`, or `all`), "
                "`/ci cancel` (stop running builds), and `/ci help`."
            )
        else:
            guidance = (
                "- **Fork PRs don't build on push:** you don't have write access, "
                "so a reviewer can run `/ci precheck` (non-TPU checks) or `/ci run` "
                "(TPU tests; optionally combine `functional`, `perf-eval`, "
                "`perf-full`, or `all`) "
                "for you.\n"
                "- **Control & help:** `/ci cancel` stops running builds; "
                "`/ci help` is open to anyone."
            )
    else:
        scope = "on non-`main` branches"
        if can_write:
            guidance = (
                "- **On push:** pushes run only GitHub Actions pre-commit; "
                "Buildkite builds (CPU tests, wheels, TPU) start only when someone "
                "comments `/ci precheck` or `/ci run`.\n"
                "- **On-demand commands:** comment `/ci precheck` (pre-commit, type "
                "check, CPU tests, wheel builds) or `/ci run` (TPU tests; optionally "
                "combine `functional`, `perf-eval`, `perf-full`, or `all`).\n"
                "- **Control & help:** `/ci cancel` stops running builds; `/ci help` "
                "lists all commands."
            )
        else:
            guidance = (
                "- **On push:** Buildkite builds don't start automatically on "
                "non-`main` branches, and you don't have write access—a reviewer "
                "can run `/ci precheck` (non-TPU checks) or `/ci run` (TPU tests; "
                "optionally combine `functional`, `perf-eval`, `perf-full`, or "
                "`all`) for you.\n"
                "- **Control & help:** `/ci cancel` stops running builds; "
                "`/ci help` is open to anyone."
            )
    body = (
        f"✅ @{author}, thanks for the PR. How CI works {scope}:\n\n"
        f"{guidance}\n\n"
        f"{INFO_MARKER}"
    )
    _api_json(comments_url, gh_token, method="POST", payload={"body": body})
    return body


def handle_auto_merge_disabled(
    repo: str, pr_number: int, gh_token: str, *, live: bool = True
) -> str | None:
    """Post an empty `/ci merge` marker when auto-merge is disabled on a PR."""
    if _is_inert(repo, pr_number, gh_token, live=live):
        return None
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    body = (
        "Auto-merge disabled; cleared `/ci merge` extras.\n\n<!-- ci-merge-extras: -->"
    )
    _api_json(comments_url, gh_token, method="POST", payload={"body": body})
    return body


def _find_mq_status_comment_id(repo: str, pr_number: int, gh_token: str) -> int | None:
    """Return the last bot-authored merge-queue status comment ID on the PR."""
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    found: int | None = None
    page = 1
    while True:
        items = _api_json(f"{comments_url}?per_page=100&page={page}", gh_token)
        for c in items:
            user = c.get("user") if isinstance(c, dict) else None
            login = user.get("login") if isinstance(user, dict) else ""
            if (
                login == _BOT_LOGIN
                and MQ_STATUS_MARKER in (c.get("body") or "")
                and isinstance(c.get("id"), int)
            ):
                found = c["id"]
        if len(items) < 100:
            break
        page += 1
    return found


def _upsert_mq_status_comment(
    repo: str, pr_number: int, body: str, gh_token: str, *, create: bool = True
) -> str | None:
    """Update the existing merge-queue status comment, or create one if `create`."""
    comment_id = _find_mq_status_comment_id(repo, pr_number, gh_token)
    if comment_id is not None:
        url = f"https://api.github.com/repos/{repo}/issues/comments/{comment_id}"
        _api_json(url, gh_token, method="PATCH", payload={"body": body})
        return body
    if not create:
        return None
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    _api_json(comments_url, gh_token, method="POST", payload={"body": body})
    return body


def _list_mq_builds(
    base_ref: str, pr_number: int, bk_token: str
) -> list[dict[str, Any]] | None:
    """Return recent Buildkite merge-queue builds, or None on lookup failure."""
    if not bk_token or not base_ref:
        return []
    branch_pat = urllib.parse.quote(
        f"gh-readonly-queue/{base_ref}/pr-{pr_number}-*", safe=""
    )
    url = f"{_builds_url_for_base(base_ref)}?per_page=5&branch[]={branch_pat}"
    try:
        items = _api_json(url, bk_token)
    except Exception as exc:
        print(
            f"WARNING: merge-queue build lookup failed ({_err_summary(exc)})",
            file=sys.stderr,
        )
        return None
    return items if isinstance(items, list) else []


def _is_safe_buildkite_url(url: str) -> bool:
    return url.startswith("https://buildkite.com/") and not any(
        ch.isspace() or ch in "()<>" for ch in url
    )


def _format_build_link(build: dict[str, Any]) -> str:
    num = build.get("number")
    url = str(build.get("web_url") or "")
    label = f"Build #{num}" if num is not None else "Buildkite build"
    if _is_safe_buildkite_url(url):
        return f"[{label}]({url})"
    return label


def _format_failed_jobs(build: dict[str, Any]) -> list[str]:
    """Return sanitized markdown bullet items for blocking failed jobs."""
    lines: list[str] = []
    for job in build.get("jobs") or []:
        if job.get("state") not in ("failed", "timed_out", "expired"):
            continue
        if job.get("retried") or job.get("soft_failed"):
            continue
        raw_name = str(job.get("name") or job.get("step_key") or "unnamed step")
        name = (
            raw_name.replace("\n", " ")
            .replace("\r", " ")
            .replace("<", "")
            .replace(">", "")
            .replace("[", "(")
            .replace("]", ")")
            .strip()
        )
        url = str(job.get("web_url") or "")
        if _is_safe_buildkite_url(url):
            lines.append(f"- [{name}]({url})")
        else:
            lines.append(f"- `{name}`")
        if len(lines) >= _MAX_FAILED_JOBS_SHOWN:
            break
    return lines


def _resolve_base_ref(repo: str, pr_number: int, gh_token: str, base_ref: str) -> str:
    if base_ref:
        return base_ref
    pr = _api_json(f"https://api.github.com/repos/{repo}/pulls/{pr_number}", gh_token)
    return _base_ref(pr)


def handle_pr_enqueued(
    repo: str,
    pr_number: int,
    gh_token: str,
    bk_token: str,
    *,
    base_ref: str = "",
    live: bool = True,
    poll_attempts: int = 4,
    poll_interval: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str | None:
    """Post or update the PR's merge-queue status comment when enqueued."""
    if _is_inert(repo, pr_number, gh_token, live=live):
        return None
    base = _resolve_base_ref(repo, pr_number, gh_token, base_ref) or "main"
    queue_url = f"https://github.com/{repo}/queue/{urllib.parse.quote(base, safe='/')}"
    active: dict[str, Any] | None = None
    lookup_failed = False
    for attempt in range(max(1, poll_attempts)):
        builds = _list_mq_builds(base, pr_number, bk_token)
        if builds is None:
            lookup_failed = True
        else:
            lookup_failed = False
            active = next(
                (b for b in builds if b.get("state") in ("running", "scheduled")),
                None,
            )
        if active is not None or not bk_token:
            break
        if attempt + 1 < poll_attempts and poll_interval > 0:
            sleep_fn(poll_interval)
    if active is not None:
        text = (
            f"🚦 **Merge Queue:** Running {_format_build_link(active)} "
            f"([view merge queue]({queue_url})).\n\n{MQ_STATUS_MARKER}"
        )
    elif lookup_failed:
        text = (
            f"🚦 **Merge Queue:** Queued for merge "
            f"([view merge queue]({queue_url})). Could not look up the Buildkite "
            f"build right now.\n\n{MQ_STATUS_MARKER}"
        )
    else:
        text = (
            f"🚦 **Merge Queue:** Queued for merge "
            f"([view merge queue]({queue_url})). The Buildkite build will start "
            f"once a merge-queue slot opens.\n\n{MQ_STATUS_MARKER}"
        )
    return _upsert_mq_status_comment(repo, pr_number, text, gh_token, create=True)


def handle_pr_dequeued(
    repo: str,
    pr_number: int,
    author: str,
    gh_token: str,
    bk_token: str,
    *,
    base_ref: str = "",
    reason: str = "",
    merged: bool = False,
    is_bot: bool = False,
    live: bool = True,
) -> str | None:
    """Update merge-queue status on dequeue and ping author on eviction."""
    if _is_inert(repo, pr_number, gh_token, live=live):
        return None
    base = _resolve_base_ref(repo, pr_number, gh_token, base_ref) or "main"
    norm_reason = reason.strip().upper()
    if merged or norm_reason in _MQ_MERGED_REASONS:
        builds = _list_mq_builds(base, pr_number, bk_token) or []
        passed = next((b for b in builds if b.get("state") == "passed"), None)
        suffix = f" ({_format_build_link(passed)})" if passed else ""
        text = f"✅ **Merge Queue:** Merged{suffix}.\n\n{MQ_STATUS_MARKER}"
        return _upsert_mq_status_comment(repo, pr_number, text, gh_token, create=False)
    if norm_reason in _MQ_QUIET_REASONS:
        text = f"⏹️ **Merge Queue:** Removed from the merge queue.\n\n{MQ_STATUS_MARKER}"
        return _upsert_mq_status_comment(repo, pr_number, text, gh_token, create=False)

    fallback_reason = (
        norm_reason.lower().replace("_", " ") if norm_reason else "unknown reason"
    )
    reason_text = _MQ_REASON_LABELS.get(norm_reason, fallback_reason)
    build: dict[str, Any] | None = None
    failed_lines: list[str] = []
    if norm_reason in ("CI_FAILURE", "CI_TIMEOUT"):
        builds = _list_mq_builds(base, pr_number, bk_token) or []
        build = builds[0] if builds else None
        if build is not None:
            failed_lines = _format_failed_jobs(build)

    build_note = f" — {_format_build_link(build)}" if build is not None else ""
    status_body = (
        f"❌ **Merge Queue:** Evicted ({reason_text}){build_note}.\n\n"
        f"{MQ_STATUS_MARKER}"
    )
    _upsert_mq_status_comment(repo, pr_number, status_body, gh_token, create=False)

    mention = (
        f"@{author}, " if author and not is_bot and not author.endswith("[bot]") else ""
    )
    if norm_reason == "MERGE_CONFLICT":
        next_step = (
            "Rebase onto the latest target branch to resolve conflicts, wait for "
            "prechecks to pass, then click **Merge when ready** or comment `/ci merge`."
        )
    elif norm_reason == "BRANCH_PROTECTIONS":
        next_step = (
            "Check that required reviews and status checks are satisfied, then "
            "click **Merge when ready** or comment `/ci merge` to re-queue."
        )
    else:
        next_step = (
            "Fix the failure—or if it looks like a flake, click **Merge when ready** "
            "or comment `/ci merge` to re-queue."
        )
    parts = [f"❌ {mention}removed from the merge queue ({reason_text}){build_note}."]
    if failed_lines:
        parts.append("Failed step(s):\n" + "\n".join(failed_lines))
    parts.append(next_step)
    eviction_body = "\n\n".join(parts)
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    _api_json(comments_url, gh_token, method="POST", payload={"body": eviction_body})
    return eviction_body


def handle_comment(
    repo: str,
    pr_number: int,
    author: str,
    comment_body: str,
    gh_token: str,
    bk_token: str,
    *,
    live: bool = True,
) -> str | None:
    """Process a PR comment and return the posted reply (or None if ignored)."""
    line = find_ci_line(comment_body)
    if line is None or _is_inert(repo, pr_number, gh_token, live=live):
        return None
    comments_url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"

    def reply(text: str) -> str:
        _api_json(comments_url, gh_token, method="POST", payload={"body": text})
        return text

    parts = line.split()
    if len(parts) >= 2 and parts[1] == "help":
        _, _, err = parse_ci_line(line)
        return reply(err if err is not None else HELP_TEXT)

    cmd_name = (
        f"/ci {parts[1]}" if len(parts) > 1 and parts[1] in VALID_SUBCOMMANDS else "/ci"
    )
    if not has_write_access(repo, author, gh_token):
        return reply(
            f"@{author}, `{cmd_name}` needs write access to this repo. "
            "A reviewer can run it for you (comment `/ci help` for commands)."
        )
    subcmd, extras, err = parse_ci_line(line)
    if err is not None or subcmd is None or extras is None:
        return reply(err or "")
    pr = _api_json(f"https://api.github.com/repos/{repo}/pulls/{pr_number}", gh_token)
    if subcmd == "cancel":
        # Cancel undoes everything: builds, the queue entry, auto-merge, and extras.
        # Leaving the queue destroys the merge group, which cancels its build.
        parts: list[str] = []
        try:
            cancelled = _cancel_pr_builds(pr, repo, pr_number, bk_token)
            if cancelled:
                nums = ", ".join(f"#{n}" for n in cancelled)
                noun = "build" if len(cancelled) == 1 else "builds"
                parts.append(
                    f"Cancelled {noun} {nums}. Comment `/ci precheck` to get a green "
                    "check again before merging."
                )
            else:
                parts.append("No running PR builds to cancel.")
        except Exception as exc:
            parts.append(f"@{author}, could not cancel builds ({_err_summary(exc)}).")
        try:
            parts += _leave_merge(pr, gh_token)
        except Exception as exc:
            parts.append(
                f"Could not leave the merge queue ({_err_summary(exc)}); click "
                "**Remove from queue** on the GitHub PR page."
            )
        return reply(" ".join(parts) + "\n\n<!-- ci-merge-extras: -->")
    if pr.get("state") != "open":
        return reply(
            f"PR #{pr_number} is closed; reopen it before running `/ci {subcmd}`."
        )
    if subcmd == "merge":
        base_ref = _base_ref(pr)
        if "precheck-only" in extras and base_ref.startswith("releases/"):
            return reply("`releases/*` merges always run the full gate.")
        extras_csv = ",".join(extras)
        marker = (
            f"<!-- ci-merge-extras: {extras_csv} -->\n"
            f"<!-- ci-merge-actor: {author} -->\n"
            f"<!-- ci-merge-sha: {pr['head']['sha']} -->"
            if extras_csv
            else "<!-- ci-merge-extras: -->"
        )
        if extras == ["precheck-only"]:
            text = (
                "Queued for merge with prechecks only (no TPU) once approved and "
                "green. To leave the queue, click **Disable auto-merge** or "
                "**Remove from queue** on the GitHub PR page.\n\n"
                f"{marker}"
            )
        else:
            extras_note = ", ".join(extras) if extras else "none"
            extras_set = set(extras)
            if (
                {"all", "nightly-suite"} & extras_set
                or {"functional", "perf-full"} <= extras_set
            ):
                extras_note += ", ~3–4h of TPU; the queue waits for it"
            elif {"functional", "perf-full"} & extras_set:
                extras_note += ", extended TPU run; the queue waits for it"
            text = (
                f"Queued for merge once approved and green (extras: {extras_note}). "
                "To cancel, click **Disable auto-merge** or **Remove from queue** "
                "on the GitHub PR page.\n\n"
                f"{marker}"
            )
        # Post the marker before enabling auto-merge: an approved, green PR enters
        # the queue at once, and its queue build reads the marker from comments.
        posted = reply(text)
        if not pr.get("auto_merge"):
            gql = _api_json(
                GITHUB_GRAPHQL_URL,
                gh_token,
                method="POST",
                payload={
                    "query": _AUTO_MERGE_MUTATION,
                    "variables": {"id": pr["node_id"]},
                },
            )
            if gql.get("errors"):
                reason = gql["errors"][0].get("message", "GraphQL error")
                return reply(
                    f"@{author}, could not enable auto-merge on PR #{pr_number}: "
                    f"{reason}\n\n<!-- ci-merge-extras: -->"
                )
        return posted
    if subcmd == "precheck":
        head_sha = pr["head"]["sha"]
        sha7 = head_sha[:7]
        notes, actions_ok = _run_pr_actions_prechecks(repo, head_sha, gh_token)
        bk_ok = True
        try:
            build = _trigger_build(
                pr,
                repo,
                pr_number,
                f"/ci precheck (PR #{pr_number} by @{author})",
                {"CI_PRECHECK": "1"},
                bk_token,
                gh_token,
            )
            notes.append(f"Buildkite CPU checks ({build['web_url']})")
        except Exception as exc:
            bk_ok = False
            notes.append(f"Buildkite CPU checks failed ({_err_summary(exc)})")
        bullets = "\n".join(f"- {note}" for note in notes)
        if actions_ok and bk_ok:
            return reply(f"Started prechecks on `{sha7}`:\n\n{bullets}")
        return reply(f"Prechecks on `{sha7}` (partial):\n\n{bullets}")
    cmd_text = "/ci run" + (f" {' '.join(extras)}" if extras else "")
    try:
        build = _trigger_build(
            pr,
            repo,
            pr_number,
            f"{cmd_text} (PR #{pr_number} by @{author})",
            {"CI_RUN_TPU": "1", "CI_EXTRAS": ",".join(extras)},
            bk_token,
            gh_token,
        )
    except Exception as exc:
        return reply(f"@{author}, could not start `{cmd_text}` ({_err_summary(exc)}).")
    extras_label = ", ".join(extras) if extras else "none"
    return reply(
        f"Started `{cmd_text}` on `{pr['head']['sha'][:7]}` "
        f"(extras: {extras_label}): {build['web_url']}\n\n"
        "The merge queue waits for this run. To merge without it, comment "
        "`/ci cancel`, then `/ci precheck`."
    )


if __name__ == "__main__":
    repo, pr_num = os.environ["GITHUB_REPOSITORY"], int(os.environ["PR_NUMBER"])
    actor, gh_tok = os.environ["ACTOR_LOGIN"], os.environ["GH_TOKEN"]
    live = os.environ.get("CI_COMMANDS_LIVE", "").lower() == "true"
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request_target":
        action = os.environ.get("GITHUB_EVENT_ACTION", "")
        if action == "auto_merge_disabled":
            handle_auto_merge_disabled(repo, pr_num, gh_tok, live=live)
        elif action == "enqueued":
            handle_pr_enqueued(
                repo,
                pr_num,
                gh_tok,
                os.environ.get("BUILDKITE_API_TOKEN", ""),
                base_ref=os.environ.get("PR_BASE_REF", ""),
                live=live,
            )
        elif action == "dequeued":
            handle_pr_dequeued(
                repo,
                pr_num,
                actor,
                gh_tok,
                os.environ.get("BUILDKITE_API_TOKEN", ""),
                base_ref=os.environ.get("PR_BASE_REF", ""),
                reason=os.environ.get("DEQUEUE_REASON", ""),
                merged=os.environ.get("PR_MERGED", "").lower() == "true",
                is_bot=os.environ.get("ACTOR_TYPE") == "Bot",
                live=live,
            )
        else:
            handle_pr_info(
                repo,
                pr_num,
                actor,
                gh_tok,
                draft=os.environ.get("PR_DRAFT", "").lower() == "true",
                is_bot=os.environ.get("ACTOR_TYPE") == "Bot",
                base_ref=os.environ.get("PR_BASE_REF", ""),
                live=live,
            )
    else:
        body, bk_tok = (
            os.environ.get("COMMENT_BODY", ""),
            os.environ.get("BUILDKITE_API_TOKEN", ""),
        )
        handle_comment(repo, pr_num, actor, body, gh_tok, bk_tok, live=live)
    sys.exit(0)
