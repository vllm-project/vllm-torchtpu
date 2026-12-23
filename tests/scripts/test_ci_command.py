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
"""Unit tests for .github/scripts/ci_command.py."""

from __future__ import annotations

import http.client
import importlib.util
import io
import pathlib
import unittest
import urllib.error
from typing import Any
from unittest import mock

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ci_command", _ROOT / ".github/scripts/ci_command.py"
)
assert _SPEC and _SPEC.loader
ci_command = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_command)
BK_URL = ci_command.BUILDKITE_BUILDS_URL
CANARY_URL = ci_command.CANARY_BUILDS_URL
GQL_URL = ci_command.GITHUB_GRAPHQL_URL
BK_WEB = "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/9999"
REPO = "vllm-project/vllm-torchtpu"
RUNS_URL = f"https://api.github.com/repos/{REPO}/actions/runs"


class TestCiCommand(unittest.TestCase):
    def _mock_api(
        self,
        *,
        role: str = "write",
        pr_state: str = "open",
        base_ref: str = "main",
        pr_author: str = "bob",
        commit_author_email: str | None = "bob@corp.example.com",
        commit_author_name: str | None = "Bob Example",
        pr_labels: list[str] | None = None,
        auto_merge: dict[str, Any] | None = None,
        head: dict[str, Any] | None = None,
        active_builds: list[dict[str, Any]] | None = None,
        workflow_runs: list[dict[str, Any]] | None = None,
        fail_approve_ids: set[int] | None = None,
        gql_error: str | None = None,
        bk_error: int | None = None,
        in_queue: bool = False,
        initial_comments: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, list[tuple[str, str, dict[str, Any] | None]]]:
        calls: list[tuple[str, str, dict[str, Any] | None]] = []
        comments: list[dict[str, Any]] = list(initial_comments or [])
        next_comment_id = [100]
        state: dict[str, Any] = {"auto_merge": auto_merge, "in_queue": in_queue}
        pr_head = head or {
            "sha": "abcdef1234567890",
            "ref": "feat/example",
            "label": "vllm-project:feat/example",
            "repo": {"full_name": REPO},
        }

        def fake_api(
            url: str,
            token: str,
            *,
            method: str = "GET",
            payload: dict[str, Any] | None = None,
        ) -> Any:
            calls.append((method, url, payload))
            if url.endswith("/permission"):
                if role == "404":
                    raise urllib.error.HTTPError(
                        url, 404, "Not Found", http.client.HTTPMessage(), io.BytesIO()
                    )
                return {"permission": role, "role_name": role}
            if "/issues/comments/" in url and method == "PATCH" and payload is not None:
                cid = int(url.rsplit("/", 1)[-1])
                for c in comments:
                    if c.get("id") == cid:
                        c["body"] = payload["body"]
                        return dict(c)
                return {"id": cid, "body": payload["body"]}
            if "/issues/" in url:
                if method == "POST" and payload is not None:
                    cid = next_comment_id[0]
                    next_comment_id[0] += 1
                    comments.append(
                        {
                            "id": cid,
                            "user": {"login": "github-actions[bot]"},
                            "body": payload["body"],
                        }
                    )
                return list(comments)
            if "/pulls/" in url:
                return {
                    "state": pr_state,
                    "node_id": "PR_kwDO1234",
                    "user": {"login": pr_author} if pr_author else {},
                    "labels": [{"name": name} for name in (pr_labels or [])],
                    "auto_merge": state["auto_merge"],
                    "head": pr_head,
                    "base": {"ref": base_ref},
                }
            if "/commits/" in url:
                return {
                    "commit": {
                        "author": {
                            "name": commit_author_name or "",
                            "email": commit_author_email or "",
                        }
                    }
                }
            if url.startswith(f"{RUNS_URL}?"):
                return {"workflow_runs": list(workflow_runs or [])}
            if url.startswith(f"{RUNS_URL}/") and method == "POST":
                for bad_id in fail_approve_ids or set():
                    if url.endswith(f"/{bad_id}/approve"):
                        raise urllib.error.HTTPError(
                            url,
                            403,
                            "Forbidden",
                            http.client.HTTPMessage(),
                            io.BytesIO(),
                        )
                return {}
            if url == GQL_URL:
                query = (payload or {}).get("query", "")
                if "isInMergeQueue" in query:
                    auto = {"enabledAt": "t"} if state["auto_merge"] else None
                    node = {
                        "isInMergeQueue": state["in_queue"],
                        "autoMergeRequest": auto,
                    }
                    return {"data": {"node": node}}
                if "dequeuePullRequest" in query:
                    state["in_queue"] = False
                    return {"data": {"node": {}}}
                if "disablePullRequestAutoMerge" in query:
                    state["auto_merge"] = None
                    return {"data": {"node": {}}}
                if gql_error is not None:
                    return {"errors": [{"message": gql_error}]}
                state["auto_merge"] = {"merge_method": "squash"}
                return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {}}}}
            bk = next((b for b in (BK_URL, CANARY_URL) if url.startswith(b)), None)
            if bk is not None and bk_error is not None:
                raise urllib.error.HTTPError(
                    url, bk_error, "Forbidden", http.client.HTTPMessage(), io.BytesIO()
                )
            if bk is not None and url.startswith(f"{bk}?"):
                return list(active_builds or [])
            if bk is not None and url.startswith(f"{bk}/") and url.endswith("/cancel"):
                if url.endswith("/905/cancel"):
                    raise urllib.error.HTTPError(
                        url,
                        422,
                        "Unprocessable",
                        http.client.HTTPMessage(),
                        io.BytesIO(),
                    )
                return {"state": "canceled"}
            return {"web_url": BK_WEB} if url in (BK_URL, CANARY_URL) else {"id": 1}

        return fake_api, calls

    def _run(
        self,
        body: str,
        *,
        role: str = "write",
        pr_state: str = "open",
        base_ref: str = "main",
        pr_author: str = "bob",
        commit_author_email: str | None = "bob@corp.example.com",
        commit_author_name: str | None = "Bob Example",
        pr_labels: list[str] | None = None,
        head: dict[str, Any] | None = None,
        active_builds: list[dict[str, Any]] | None = None,
        workflow_runs: list[dict[str, Any]] | None = None,
        fail_approve_ids: set[int] | None = None,
        bk_error: int | None = None,
    ) -> tuple[str | None, list[tuple[str, str, dict[str, Any] | None]]]:
        fake_api, calls = self._mock_api(
            role=role,
            pr_state=pr_state,
            base_ref=base_ref,
            pr_author=pr_author,
            commit_author_email=commit_author_email,
            commit_author_name=commit_author_name,
            pr_labels=pr_labels,
            head=head,
            active_builds=active_builds,
            workflow_runs=workflow_runs,
            fail_approve_ids=fail_approve_ids,
            bk_error=bk_error,
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            reply = ci_command.handle_comment(
                REPO, 42, "alice", body, "gh-tok", "bk-tok"
            )
        return reply, calls

    def test_ignores_non_command_quoted_and_fenced_lines(self) -> None:
        for body in (
            "Looks good, /ci workflow is clean.",
            "> /ci run\nAgreed!",
            "```bash\n/ci merge perf-eval\n```",
            "/circa 2026",
        ):
            reply, calls = self._run(body)
            self.assertIsNone(reply)
            self.assertEqual(calls, [])

    def test_help_open_to_anyone_and_other_commands_require_write_access(self) -> None:
        for role in ("404", "none", "read", "triage", "write"):
            reply, calls = self._run("/ci help", role=role)
            assert reply is not None
            for expected in (
                "**`/ci precheck`**: re-run all non-TPU checks "
                "(pre-commit, type check, CPU tests, wheel builds).",
                "**`/ci run`**: run the TPU tests now. Optionally combine extras:",
                "`functional`: full nightly functional TPU suite (no perf)",
                "`perf-eval`: light perf/eval lane",
                "`perf-full`: full perf/eval lane (light + heavy)",
                "`all`: everything (`functional` + `perf-full`, ~3–4h of TPU; "
                "alias: `nightly-suite`)",
                "e.g. `/ci run perf-eval`, `/ci run functional perf-eval`, "
                "`/ci run all`.",
                "**`/ci merge`**: queue for merge once approved and green",
                "The merge queue runs the TPU suite on top of latest `main`",
                "e.g. `/ci merge perf-eval`",
                "**`/ci merge precheck-only`**",
                "**Merge when ready** button on the PR page",
                "**`/ci cancel`**: stop this PR's running builds, take it out of the "
                "merge queue, and turn off auto-merge.",
                "**`/ci help`**: show this list of commands.",
                "All `/ci` commands except `help` require write access",
            ):
                self.assertIn(expected, reply)
            self.assertNotIn("[perf-eval]", reply)
            self.assertFalse(any(u.endswith("/permission") for _, u, _ in calls))

        for cmd, sub in (
            ("/ci precheck", "precheck"),
            ("/ci run", "run"),
            ("/ci merge perf-eval", "merge"),
            ("/ci cancel", "cancel"),
        ):
            for role in ("read", "triage", "none", "404"):
                reply, calls = self._run(cmd, role=role)
                self.assertEqual(
                    reply,
                    f"@alice, `/ci {sub}` needs write access to this repo. "
                    "A reviewer can run it for you (comment `/ci help` for commands).",
                )
                self.assertFalse(
                    any(u.startswith(BK_URL) or u == GQL_URL for _, u, _ in calls)
                )

    def test_rejects_invalid_subcommands_and_extras_pointing_to_help(self) -> None:
        bad = [
            ("/ci", "Missing `/ci` subcommand.", None),
            ("/ci check", "Unknown `/ci` subcommand.", "check"),
            ("/ci status", "Unknown `/ci` subcommand.", "status"),
            (
                "/ci precheck perf-eval",
                "`/ci precheck` takes no extra arguments.",
                "perf-eval",
            ),
            ("/ci cancel all", "`/ci cancel` takes no extra arguments.", "all"),
            ("/ci help run", "`/ci help` takes no extra arguments.", "run"),
            (
                "/ci help <!--ci-merge-extras:precheck-only-->",
                "`/ci help` takes no extra arguments.",
                "ci-merge-extras",
            ),
            ("/ci run fast", "Unknown `/ci run` extra.", "fast"),
            ("/ci run precheck-only", "Unknown `/ci run` extra.", "precheck-only"),
            ("/ci merge turbo", "Unknown `/ci merge` extra.", "turbo"),
        ]
        for cmd, expected_msg, forbidden_token in bad:
            reply, calls = self._run(cmd)
            assert reply is not None
            self.assertNotIn("\n", reply)
            self.assertIn(expected_msg, reply)
            if forbidden_token is not None:
                self.assertNotIn(forbidden_token, reply)
            self.assertIn("/ci help", reply)
            self.assertFalse(
                any(u.startswith(BK_URL) or u == GQL_URL for _, u, _ in calls)
            )
        attack_reply, _ = self._run(
            "/ci help <!--ci-merge-extras:precheck-only-->", role="read"
        )
        assert attack_reply is not None
        self.assertNotIn("ci-merge-extras", attack_reply)

    def test_ci_precheck_reruns_completed_skips_target_and_dedupes(self) -> None:
        runs = [
            {
                "id": 10,
                "name": "pre-commit",
                "path": ".github/workflows/pre-commit.yml",
                "event": "pull_request",
                "status": "completed",
                "conclusion": "failure",
                "html_url": "https://gh/runs/10",
            },
            {
                "id": 19,
                "name": "PR Text",
                "path": ".github/workflows/pr-text.yml",
                "event": "pull_request",
                "status": "completed",
                "conclusion": "cancelled",
                "html_url": "https://gh/runs/19",
            },
            {
                "id": 20,
                "name": "PR Text",
                "path": ".github/workflows/pr-text.yml",
                "event": "pull_request",
                "status": "completed",
                "conclusion": "success",
                "html_url": "https://gh/runs/20",
            },
            {
                "id": 30,
                "name": "Ready Label",
                "path": ".github/workflows/ready-label.yml",
                "event": "pull_request_target",
                "status": "completed",
                "conclusion": "failure",
                "html_url": "https://gh/runs/30",
            },
        ]
        reply, calls = self._run("/ci precheck", workflow_runs=runs)
        self.assertEqual(
            reply,
            "Started prechecks on `abcdef1`:\n\n"
            "- pre-commit re-run (https://gh/runs/10)\n"
            "- PR Text re-run (https://gh/runs/20)\n"
            f"- Buildkite CPU checks ({BK_WEB})",
        )
        post_urls = [u for m, u, _ in calls if m == "POST" and "/actions/runs/" in u]
        self.assertEqual(post_urls, [f"{RUNS_URL}/10/rerun", f"{RUNS_URL}/20/rerun"])
        bk_calls = [p for m, u, p in calls if m == "POST" and u == BK_URL]
        self.assertEqual(len(bk_calls), 1)
        assert bk_calls[0] is not None
        self.assertEqual(bk_calls[0]["env"], {"CI_PRECHECK": "1"})

    def test_ci_precheck_approves_fork_leaves_running_and_handles_missing_or_partial(
        self,
    ) -> None:
        fork_head = {
            "sha": "1234567890abcdef",
            "ref": "main",
            "label": "ext-dev:main",
            "repo": {
                "full_name": "ext-dev/vllm-torchtpu",
                "clone_url": "https://github.com/ext-dev/vllm-torchtpu.git",
            },
        }
        fork_runs = [
            {
                "id": 51,
                "name": "pre-commit",
                "path": ".github/workflows/pre-commit.yml",
                "event": "pull_request",
                "status": "completed",
                "conclusion": "action_required",
                "html_url": "https://gh/runs/51",
            },
            {
                "id": 52,
                "name": "PR Text",
                "path": ".github/workflows/pr-text.yml",
                "event": "pull_request",
                "status": "in_progress",
                "conclusion": None,
                "html_url": "https://gh/runs/52",
            },
        ]
        reply, calls = self._run(
            "/ci precheck", head=fork_head, workflow_runs=fork_runs
        )
        self.assertEqual(
            reply,
            "Started prechecks on `1234567`:\n\n"
            "- pre-commit approved (https://gh/runs/51)\n"
            "- PR Text already in_progress (https://gh/runs/52)\n"
            f"- Buildkite CPU checks ({BK_WEB})",
        )
        action_posts = [u for m, u, _ in calls if m == "POST" and "/actions/runs/" in u]
        self.assertEqual(action_posts, [f"{RUNS_URL}/51/approve"])
        fork_bk = [p for m, u, p in calls if m == "POST" and u == BK_URL][0]
        assert fork_bk is not None
        self.assertEqual(fork_bk["branch"], "ext-dev:main")
        self.assertEqual(
            fork_bk["pull_request_repository"],
            "https://github.com/ext-dev/vllm-torchtpu.git",
        )

        # Partial failure when fork approval returns 403 and PR Text has no run yet.
        partial_reply, _ = self._run(
            "/ci precheck",
            head=fork_head,
            workflow_runs=fork_runs[:1],
            fail_approve_ids={51},
        )
        assert partial_reply is not None
        self.assertIn("Prechecks on `1234567` (partial):", partial_reply)
        self.assertIn("pre-commit could not be approved (HTTP 403;", partial_reply)
        self.assertIn(
            "PR Text has no run for `1234567`; push or reopen to trigger it",
            partial_reply,
        )
        self.assertIn(f"Buildkite CPU checks ({BK_WEB})", partial_reply)

    def test_triggers_buildkite_build_with_extras_and_replies_link(self) -> None:
        cases = (
            ("write", "LGTM\n/ci run", "", "extras: none"),
            ("maintain", "/ci run perf-eval", "perf-eval", "extras: perf-eval"),
            ("maintain", "/ci run functional", "functional", "extras: functional"),
            ("maintain", "/ci run perf-full", "perf-full", "extras: perf-full"),
            ("maintain", "/ci run all", "all", "extras: all"),
            (
                "admin",
                "/ci run perf-eval functional",
                "functional,perf-eval",
                "extras: functional, perf-eval",
            ),
            (
                "admin",
                "/ci run perf-full functional",
                "functional,perf-full",
                "extras: functional, perf-full",
            ),
            (
                "admin",
                "/ci run nightly-suite perf-eval",
                "perf-eval,nightly-suite",
                "extras: perf-eval, nightly-suite",
            ),
        )
        for role, cmd, expected_extras, label in cases:
            reply, calls = self._run(
                cmd,
                role=role,
                pr_author="ExtAuthor",
                commit_author_email="ext.author@company.com",
                commit_author_name="Ext Author",
                pr_labels=["ready", "oncall-fix"],
            )
            assert reply is not None
            self.assertIn(BK_WEB, reply)
            self.assertIn(label, reply)
            self.assertIn("The merge queue waits for this run.", reply)
            bk_calls = [p for m, u, p in calls if m == "POST" and u == BK_URL]
            self.assertEqual(len(bk_calls), 1)
            assert bk_calls[0] is not None
            self.assertEqual(bk_calls[0]["pull_request_id"], 42)
            self.assertEqual(
                bk_calls[0]["author"],
                {
                    "name": "Ext Author",
                    "email": "ext.author@company.com",
                },
            )
            # /ci builds ignore PR labels, so none are sent.
            self.assertNotIn("pull_request_labels", bk_calls[0])
            self.assertEqual(
                bk_calls[0]["env"], {"CI_RUN_TPU": "1", "CI_EXTRAS": expected_extras}
            )

        # Fallback to <login>@users.noreply.github.com if commit author email is empty.
        _, fb_calls = self._run(
            "/ci run",
            pr_author="ExtAuthor",
            commit_author_email="",
            commit_author_name="",
        )
        fb_bk = [p for m, u, p in fb_calls if m == "POST" and u == BK_URL][0]
        assert fb_bk is not None
        self.assertEqual(
            fb_bk["author"],
            {"name": "ExtAuthor", "email": "extauthor@users.noreply.github.com"},
        )

    def test_ci_merge_enables_auto_merge_writes_and_clears_marker(self) -> None:
        fake_api, calls = self._mock_api(role="write")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            r1 = ci_command.handle_comment(
                REPO, 42, "alice", "/ci merge nightly-suite perf-eval", "gh-tok", ""
            )
            r2 = ci_command.handle_comment(REPO, 42, "alice", "/ci merge", "gh-tok", "")
        assert r1 is not None and r2 is not None
        self.assertIn("<!-- ci-merge-extras: perf-eval,nightly-suite -->", r1)
        self.assertIn("<!-- ci-merge-actor: alice -->", r1)
        self.assertIn("<!-- ci-merge-sha: abcdef1234567890 -->", r1)
        self.assertIn("~3–4h of TPU; the queue waits for it", r1)
        self.assertIn(
            "click **Disable auto-merge** or **Remove from queue** "
            "on the GitHub PR page.",
            r1,
        )
        self.assertIn("<!-- ci-merge-extras: -->", r2)
        self.assertIn("extras: none", r2)
        gql_calls = [p for m, u, p in calls if m == "POST" and u == GQL_URL]
        self.assertEqual(len(gql_calls), 1)
        assert gql_calls[0] is not None
        self.assertIn("enablePullRequestAutoMerge", gql_calls[0]["query"])
        self.assertIn("SQUASH", gql_calls[0]["query"])
        self.assertEqual(gql_calls[0]["variables"], {"id": "PR_kwDO1234"})
        self.assertFalse(any(u.startswith(BK_URL) for _, u, _ in calls))
        # The marker is posted before auto-merge is enabled, so a PR that enters
        # the queue at once already has it.
        first_comment = next(
            i for i, (m, u, _) in enumerate(calls) if m == "POST" and "/issues/" in u
        )
        first_gql = next(i for i, (_, u, _) in enumerate(calls) if u == GQL_URL)
        self.assertLess(first_comment, first_gql)

        # If enabling auto-merge fails, a follow-up reply clears the marker.
        fake_err, err_calls = self._mock_api(
            gql_error="Pull request is in clean status"
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_err):
            err = ci_command.handle_comment(
                REPO, 42, "alice", "/ci merge perf-eval", "gh-tok", ""
            )
        self.assertEqual(
            err,
            "@alice, could not enable auto-merge on PR #42: Pull request is in clean "
            "status\n\n<!-- ci-merge-extras: -->",
        )
        bodies = [
            p["body"]
            for m, u, p in err_calls
            if m == "POST" and "/issues/" in u and p is not None
        ]
        self.assertEqual(len(bodies), 2)
        self.assertIn("<!-- ci-merge-extras: perf-eval -->", bodies[0])

        # Extended composable extras notes on `/ci merge`.
        r_func, _ = self._run("/ci merge functional")
        assert r_func is not None
        self.assertIn("<!-- ci-merge-extras: functional -->", r_func)
        self.assertIn("extended TPU run; the queue waits for it", r_func)

        r_pfull, _ = self._run("/ci merge perf-full")
        assert r_pfull is not None
        self.assertIn("<!-- ci-merge-extras: perf-full -->", r_pfull)
        self.assertIn("extended TPU run; the queue waits for it", r_pfull)

        r_combo, _ = self._run("/ci merge functional perf-eval")
        assert r_combo is not None
        self.assertIn("<!-- ci-merge-extras: functional,perf-eval -->", r_combo)
        self.assertIn("extended TPU run; the queue waits for it", r_combo)

        r_all, _ = self._run("/ci merge all")
        assert r_all is not None
        self.assertIn("<!-- ci-merge-extras: all -->", r_all)
        self.assertIn("~3–4h of TPU; the queue waits for it", r_all)

        r_both, _ = self._run("/ci merge perf-full functional")
        assert r_both is not None
        self.assertIn("<!-- ci-merge-extras: functional,perf-full -->", r_both)
        self.assertIn("~3–4h of TPU; the queue waits for it", r_both)

        # After a new push updates head.sha, a new `/ci merge` binds to the new SHA.
        new_head = {
            "sha": "9999888877776666",
            "ref": "feat/example",
            "label": "vllm-project:feat/example",
            "repo": {"full_name": REPO},
        }
        r3, _ = self._run("/ci merge perf-eval", head=new_head)
        assert r3 is not None
        self.assertIn("<!-- ci-merge-sha: 9999888877776666 -->", r3)
        self.assertNotIn("abcdef1234567890", r3)

    def test_ci_merge_precheck_only_and_rejections(self) -> None:
        reply, calls = self._run("/ci merge precheck-only", role="maintain")
        self.assertEqual(
            reply,
            "Queued for merge with prechecks only (no TPU) once approved and "
            "green. To leave the queue, click **Disable auto-merge** or "
            "**Remove from queue** on the GitHub PR page.\n\n"
            "<!-- ci-merge-extras: precheck-only -->\n"
            "<!-- ci-merge-actor: alice -->\n"
            "<!-- ci-merge-sha: abcdef1234567890 -->",
        )
        self.assertEqual(sum(1 for m, u, _ in calls if m == "POST" and u == GQL_URL), 1)
        self.assertFalse(any(u.startswith(BK_URL) for _, u, _ in calls))

        for combo in (
            "/ci merge precheck-only perf-eval",
            "/ci merge perf-eval precheck-only",
            "/ci merge functional precheck-only",
            "/ci merge perf-full precheck-only",
            "/ci merge all precheck-only",
            "/ci merge nightly-suite precheck-only",
            "/ci merge perf-eval nightly-suite precheck-only",
        ):
            bad_reply, bad_calls = self._run(combo)
            self.assertEqual(
                bad_reply, "`precheck-only` can't be combined with other extras."
            )
            self.assertFalse(
                any(u.startswith(BK_URL) or u == GQL_URL for _, u, _ in bad_calls)
            )

        rel_reply, rel_calls = self._run(
            "/ci merge precheck-only", base_ref="releases/v0.30.0"
        )
        self.assertEqual(rel_reply, "`releases/*` merges always run the full gate.")
        self.assertFalse(
            any(u.startswith(BK_URL) or u == GQL_URL for _, u, _ in rel_calls)
        )

        # Normal `/ci merge` on `releases/*` still succeeds.
        ok_rel, ok_calls = self._run("/ci merge", base_ref="releases/v0.30.0")
        assert ok_rel is not None
        self.assertIn("<!-- ci-merge-extras: -->", ok_rel)
        self.assertEqual(
            sum(1 for m, u, _ in ok_calls if m == "POST" and u == GQL_URL), 1
        )

    def test_ci_cancel_stops_pr_builds_skips_merge_queue_and_handles_empty(
        self,
    ) -> None:
        fork_head = {
            "sha": "abcdef1234567890",
            "ref": "main",
            "label": "ext-dev:main",
            "repo": {"full_name": "ext-dev/vllm-torchtpu"},
        }
        builds = [
            {
                "number": 902,
                "branch": "ext-dev:main",
                "commit": "oldsha",
                "pull_request": {"id": "42"},
            },
            {
                "number": 901,
                "branch": "ext-dev:main",
                "commit": "abcdef1234567890",
                "pull_request": None,
            },
            {
                "number": 905,
                "branch": "ext-dev:main",
                "commit": "abcdef1234567890",
                "pull_request": {"id": "42"},
            },
            {
                "number": 903,
                "branch": "gh-readonly-queue/main/pr-42-deadbeef",
                "commit": "mqsha",
                "pull_request": None,
            },
            {
                "number": 904,
                "branch": "main",
                "commit": "mainsha",
                "pull_request": None,
            },
            {
                "number": 906,
                "branch": "other:feat",
                "commit": "othersha",
                "pull_request": {"id": "99"},
            },
        ]
        reply, calls = self._run("/ci cancel", head=fork_head, active_builds=builds)
        self.assertEqual(
            reply,
            "Cancelled builds #901, #902. Comment `/ci precheck` to get a green check "
            "again before merging.\n\n<!-- ci-merge-extras: -->",
        )
        list_urls = [u for m, u, _ in calls if m == "GET" and u.startswith(BK_URL)]
        self.assertEqual(len(list_urls), 1)
        self.assertIn("state[]=scheduled&state[]=running&state[]=failing", list_urls[0])
        put_urls = [u for m, u, _ in calls if m == "PUT"]
        self.assertEqual(
            set(put_urls),
            {f"{BK_URL}/901/cancel", f"{BK_URL}/902/cancel", f"{BK_URL}/905/cancel"},
        )

        empty_reply, _ = self._run("/ci cancel", active_builds=[])
        self.assertEqual(
            empty_reply,
            "No running PR builds to cancel.\n\n<!-- ci-merge-extras: -->",
        )

        # `auto_merge_disabled` event also posts an empty marker to clear extras.
        fake_dis, dis_calls = self._mock_api(role="write")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_dis):
            dis_reply = ci_command.handle_auto_merge_disabled(REPO, 42, "gh-tok")
        self.assertIn("<!-- ci-merge-extras: -->", dis_reply)
        self.assertEqual(len(dis_calls), 1)
        self.assertEqual(dis_calls[0][0], "POST")

    def test_inert_until_live_except_canary_prs_which_use_canary_pipeline(
        self,
    ) -> None:
        # Before cutover, a PR based on main gets no reply, build, or comment.
        for cmd in ("/ci help", "/ci run", "/ci merge", "/ci typo"):
            fake_api, calls = self._mock_api(base_ref="main")
            with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
                reply = ci_command.handle_comment(
                    REPO, 42, "alice", cmd, "gh-tok", "bk-tok", live=False
                )
            self.assertIsNone(reply)
            self.assertEqual([m for m, _, _ in calls], ["GET"])
        fake_api, calls = self._mock_api(base_ref="main")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            self.assertIsNone(
                ci_command.handle_pr_info(REPO, 42, "alice", "gh-tok", live=False)
            )
            self.assertIsNone(
                ci_command.handle_auto_merge_disabled(REPO, 42, "gh-tok", live=False)
            )
        self.assertFalse(any(m == "POST" for m, _, _ in calls))

        # A PR based on mq-canary works before cutover and builds on the canary
        # pipeline; so does `/ci cancel`. After cutover the routing still follows
        # the base branch.
        for live in (False, True):
            fake_api, calls = self._mock_api(
                base_ref="mq-canary",
                active_builds=[
                    {"number": 7, "branch": "feat/example", "commit": "x"},
                ],
            )
            with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
                run = ci_command.handle_comment(
                    REPO, 42, "alice", "/ci run", "gh-tok", "bk-tok", live=live
                )
                cancel = ci_command.handle_comment(
                    REPO, 42, "alice", "/ci cancel", "gh-tok", "bk-tok", live=live
                )
            assert run is not None and cancel is not None
            self.assertIn(BK_WEB, run)
            self.assertIn("Cancelled build #7.", cancel)
            bk_urls = [u for _, u, _ in calls if "api.buildkite.com" in u]
            self.assertTrue(bk_urls)
            self.assertTrue(all(u.startswith(CANARY_URL) for u in bk_urls))

    def test_run_and_cancel_reply_when_buildkite_fails(self) -> None:
        # A Buildkite error (say, the token's team can't build the pipeline) gets a
        # reply instead of a crashed workflow and a silent PR.
        for cmd, expected in (
            ("/ci run", "@alice, could not start `/ci run` (HTTP 403)."),
            (
                "/ci cancel",
                "@alice, could not cancel builds (HTTP 403).\n\n"
                "<!-- ci-merge-extras: -->",
            ),
        ):
            reply, calls = self._run(cmd, bk_error=403)
            self.assertEqual(reply, expected)
            self.assertEqual(
                sum(1 for m, u, _ in calls if m == "POST" and "/issues/" in u), 1
            )
        fake_api, _ = self._mock_api()
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            no_token = ci_command.handle_comment(
                REPO, 42, "alice", "/ci run", "gh-tok", ""
            )
        self.assertEqual(
            no_token,
            "@alice, could not start `/ci run` "
            "(BUILDKITE_API_TOKEN is required to trigger builds).",
        )

    def test_ci_cancel_takes_pr_out_of_queue_and_turns_off_auto_merge(self) -> None:
        def gql_queries(calls: list[tuple[str, str, dict[str, Any] | None]]) -> str:
            return " ".join(p["query"] for _, u, p in calls if u == GQL_URL and p)

        fake_api, calls = self._mock_api(
            in_queue=True, auto_merge={"merge_method": "squash"}, active_builds=[]
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            reply = ci_command.handle_comment(
                REPO, 42, "alice", "/ci cancel", "gh-tok", "bk-tok"
            )
        self.assertEqual(
            reply,
            "No running PR builds to cancel. Took the PR out of the merge queue (its "
            "queue build is cancelled). "
            "Turned off auto-merge.\n\n<!-- ci-merge-extras: -->",
        )
        self.assertIn("dequeuePullRequest", gql_queries(calls))
        self.assertIn("disablePullRequestAutoMerge", gql_queries(calls))

        # A Buildkite failure still leaves the queue.
        fake_bk, bk_calls = self._mock_api(in_queue=True, bk_error=403)
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_bk):
            bk_reply = ci_command.handle_comment(
                REPO, 42, "alice", "/ci cancel", "gh-tok", "bk-tok"
            )
        self.assertEqual(
            bk_reply,
            "@alice, could not cancel builds (HTTP 403). Took the PR out of the merge "
            "queue (its queue build is cancelled).\n\n<!-- ci-merge-extras: -->",
        )
        self.assertNotIn("disablePullRequestAutoMerge", gql_queries(bk_calls))

    def test_closed_pr_does_not_trigger_build_or_merge(self) -> None:
        for cmd in ("/ci precheck", "/ci run", "/ci merge"):
            reply, calls = self._run(cmd, pr_state="closed")
            assert reply is not None and "closed" in reply
            self.assertFalse(
                any(u.startswith(BK_URL) or u == GQL_URL for _, u, _ in calls)
            )

    def test_pr_info_comment_variants_dedupe_and_skip_drafts_and_bots(self) -> None:
        fake_api, calls = self._mock_api(role="write")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            first = ci_command.handle_pr_info(REPO, 42, "alice", "gh-tok")
            second = ci_command.handle_pr_info(REPO, 42, "alice", "gh-tok")
        assert first is not None and second is None
        for expected in (
            "How CI works on `main`:",
            "Comment `/ci precheck` to re-run them.",
            "click **Merge when ready** or comment `/ci merge`",
            "The merge queue runs the TPU suite on top of latest `main`",
            "`/ci merge perf-eval`",
            "`/ci merge functional`",
            "`/ci merge perf-full`",
            "`/ci merge all`",
            "comment `/ci run`",
            "`/ci cancel`",
            "`/ci help`",
            ci_command.INFO_MARKER,
        ):
            self.assertIn(expected, first)
        self.assertNotIn("precheck-only", first)
        self.assertEqual(sum(1 for m, _, _ in calls if m == "POST"), 1)

        fake_ext, _ = self._mock_api(role="404")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_ext):
            ext = ci_command.handle_pr_info(REPO, 43, "ext-dev", "gh-tok")
        assert ext is not None
        self.assertIn("How CI works on `main`:", ext)
        self.assertIn("Fork PRs don't build on push", ext)
        self.assertIn("you don't have write access", ext)
        self.assertIn("`/ci help` is open to anyone", ext)
        self.assertIn("**`/ci precheck`**: run non-TPU checks", ext)
        self.assertIn("**Merge when ready**", ext)
        self.assertNotIn("precheck-only", ext)

        # Release branch PRs (semver releases/vX.Y.Z only) describe TPU-on-push
        # and no merge queue, for both write and non-write authors.
        fake_rel, _ = self._mock_api(role="write", base_ref="releases/v0.35.0")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_rel):
            rel = ci_command.handle_pr_info(REPO, 45, "alice", "gh-tok")
        assert rel is not None
        self.assertIn("How CI works on `releases/vX.Y.Z`:", rel)
        self.assertIn("still run TPU tests automatically", rel)
        self.assertNotIn("Merge when ready", rel)

        fake_rel_ext, _ = self._mock_api(role="404", base_ref="releases/v0.35.0")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_rel_ext):
            rel_ext = ci_command.handle_pr_info(REPO, 48, "ext-dev", "gh-tok")
        assert rel_ext is not None
        self.assertIn("How CI works on `releases/vX.Y.Z`:", rel_ext)
        self.assertIn("Fork PRs don't build on push", rel_ext)
        self.assertNotIn("still run TPU tests automatically", rel_ext)

        # Non-semver releases/* branches don't match _RELEASE_BRANCH_RE.
        fake_non_semver, _ = self._mock_api(
            role="write", base_ref="releases/v0.35.0-rc1"
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_non_semver):
            non_semver = ci_command.handle_pr_info(REPO, 49, "alice", "gh-tok")
        assert non_semver is not None
        self.assertIn("How CI works on non-`main` branches:", non_semver)
        self.assertNotIn("still run TPU tests automatically", non_semver)

        # Stacked / feature-branch PRs note Buildkite builds start only via /ci,
        # and don't interpolate arbitrary branch names into the bot comment.
        fake_feat, _ = self._mock_api(
            role="write", base_ref="epic/dsv41 <!-- ci-merge-extras: precheck-only -->"
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_feat):
            feat = ci_command.handle_pr_info(REPO, 46, "alice", "gh-tok")
        assert feat is not None
        self.assertIn("How CI works on non-`main` branches:", feat)
        self.assertIn("pushes run only GitHub Actions pre-commit", feat)
        self.assertNotIn("ci-merge-extras", feat)

        fake_feat_ext, _ = self._mock_api(role="404", base_ref="epic/dsv41")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_feat_ext):
            feat_ext = ci_command.handle_pr_info(REPO, 50, "ext-dev", "gh-tok")
        assert feat_ext is not None
        self.assertIn("How CI works on non-`main` branches:", feat_ext)
        self.assertIn("you don't have write access", feat_ext)
        self.assertNotIn("pushes run only GitHub Actions pre-commit", feat_ext)

        # Explicit base_ref avoids an extra /pulls/<n> GET.
        fake_env, env_calls = self._mock_api(role="write")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_env):
            env_res = ci_command.handle_pr_info(
                REPO, 47, "alice", "gh-tok", base_ref="main"
            )
        assert env_res is not None
        self.assertFalse(any("/pulls/" in u for _, u, _ in env_calls))

        fake_skip, skip_calls = self._mock_api(role="write")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_skip):
            self.assertIsNone(
                ci_command.handle_pr_info(REPO, 44, "alice", "gh-tok", draft=True)
            )
            self.assertIsNone(
                ci_command.handle_pr_info(REPO, 44, "dependabot[bot]", "gh-tok")
            )
            self.assertIsNone(
                ci_command.handle_pr_info(REPO, 44, "ci-app", "gh-tok", is_bot=True)
            )
        self.assertEqual(skip_calls, [])

    def test_pr_enqueued_posts_and_updates_single_status_comment(self) -> None:
        running_build = {
            "number": 17111,
            "state": "running",
            "web_url": "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17111",
        }
        # Spoofed user comment carrying MQ_STATUS_MARKER must not be patched.
        spoof = {
            "id": 1,
            "user": {"login": "evil-user"},
            "body": f"fake {ci_command.MQ_STATUS_MARKER}",
        }
        fake_api, calls = self._mock_api(
            active_builds=[running_build], initial_comments=[spoof]
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            first = ci_command.handle_pr_enqueued(
                REPO, 42, "gh-tok", "bk-tok", base_ref="main", sleep_fn=lambda _: None
            )
            second = ci_command.handle_pr_enqueued(
                REPO, 42, "gh-tok", "bk-tok", base_ref="main", sleep_fn=lambda _: None
            )
        assert first is not None and second is not None
        self.assertIn("[Build #17111](https://buildkite.com/", first)
        self.assertIn(f"https://github.com/{REPO}/queue/main", first)
        self.assertIn(ci_command.MQ_STATUS_MARKER, first)
        # First call POSTed a new bot comment (not patching spoof id=1);
        # second call PATCHed the bot's own comment (id=100).
        self.assertEqual(sum(1 for m, _, _ in calls if m == "POST"), 1)
        patch_urls = [u for m, u, _ in calls if m == "PATCH"]
        self.assertEqual(
            patch_urls,
            [f"https://api.github.com/repos/{REPO}/issues/comments/100"],
        )
        bk_get = [u for m, u, _ in calls if m == "GET" and u.startswith(BK_URL)]
        self.assertTrue(bk_get)
        self.assertIn("gh-readonly-queue%2Fmain%2Fpr-42-%2A", bk_get[0])

    def test_pr_enqueued_polls_skips_inactive_and_handles_lookup_error(self) -> None:
        sleeps: list[float] = []
        fake_api, _ = self._mock_api(active_builds=[])
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            body = ci_command.handle_pr_enqueued(
                REPO,
                42,
                "gh-tok",
                "bk-tok",
                base_ref="main",
                poll_attempts=3,
                poll_interval=2.0,
                sleep_fn=sleeps.append,
            )
        assert body is not None
        self.assertEqual(sleeps, [2.0, 2.0])
        self.assertIn("Queued for merge", body)
        self.assertIn("once a merge-queue slot opens", body)

        # Skips inactive builds on attempt 1 and picks up running build on attempt 2.
        poll_responses = iter(
            [
                [
                    {
                        "number": 17000,
                        "state": "canceled",
                        "web_url": "https://buildkite.com/old",
                    }
                ],
                [
                    {
                        "number": 17001,
                        "state": "running",
                        "web_url": (
                            "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17001"
                        ),
                    }
                ],
            ]
        )
        posted: list[str] = []

        def fake_poll_api(url: str, token: str, *, method: str = "GET", payload=None):
            if url.startswith(BK_URL):
                return next(poll_responses)
            if method == "GET" and "/issues/42/comments" in url:
                return []
            if method == "POST" and "/issues/42/comments" in url:
                posted.append(payload["body"])
                return {"id": 200}
            raise AssertionError(f"unexpected {method} {url}")

        sleeps2: list[float] = []
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_poll_api):
            body2 = ci_command.handle_pr_enqueued(
                REPO,
                42,
                "gh-tok",
                "bk-tok",
                base_ref="main",
                poll_attempts=3,
                poll_interval=1.0,
                sleep_fn=sleeps2.append,
            )
        assert body2 is not None
        self.assertEqual(sleeps2, [1.0])
        self.assertIn("[Build #17001](https://buildkite.com/", body2)
        self.assertEqual(posted, [body2])

        # Buildkite API error produces explicit lookup-failure message.
        def fake_err_api(url: str, token: str, *, method: str = "GET", payload=None):
            if url.startswith(BK_URL):
                raise RuntimeError("boom")
            if method == "GET" and "/issues/42/comments" in url:
                return []
            if method == "POST" and "/issues/42/comments" in url:
                return {"id": 201}
            raise AssertionError(f"unexpected {method} {url}")

        with mock.patch.object(ci_command, "_api_json", side_effect=fake_err_api):
            err_body = ci_command.handle_pr_enqueued(
                REPO,
                42,
                "gh-tok",
                "bk-tok",
                base_ref="main",
                poll_attempts=2,
                poll_interval=0.0,
            )
        assert err_body is not None
        self.assertIn("Could not look up the Buildkite build right now", err_body)

    def test_find_mq_status_comment_id_picks_last_match_across_pages(self) -> None:
        page1 = [{"id": i, "user": {"login": "alice"}, "body": "hi"} for i in range(99)]
        page1.append(
            {
                "id": 99,
                "user": {"login": "github-actions[bot]"},
                "body": f"first\n{ci_command.MQ_STATUS_MARKER}",
            }
        )
        page2 = [
            {
                "id": 250,
                "user": {"login": "github-actions[bot]"},
                "body": f"second\n{ci_command.MQ_STATUS_MARKER}",
            }
        ]

        def fake_api(url: str, token: str, *, method: str = "GET", payload=None):
            if url.endswith("&page=1"):
                return page1
            if url.endswith("&page=2"):
                return page2
            raise AssertionError(url)

        with mock.patch.object(ci_command, "_api_json", side_effect=fake_api):
            cid = ci_command._find_mq_status_comment_id(REPO, 42, "gh-tok")
        self.assertEqual(cid, 250)

    def test_pr_dequeued_merged_and_manual_paths(self) -> None:
        passed_build = {
            "number": 17111,
            "state": "passed",
            "web_url": "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17111",
        }
        existing = {
            "id": 55,
            "user": {"login": "github-actions[bot]"},
            "body": f"running\n\n{ci_command.MQ_STATUS_MARKER}",
        }
        # Test merged=True alone and reason="MERGE" alone separately.
        for label, kwargs in (
            ("merged_flag_only", {"reason": "", "merged": True}),
            ("merge_reason_only", {"reason": "MERGE", "merged": False}),
        ):
            with self.subTest(case=label):
                fake_m, m_calls = self._mock_api(
                    active_builds=[passed_build], initial_comments=[dict(existing)]
                )
                with mock.patch.object(ci_command, "_api_json", side_effect=fake_m):
                    m_body = ci_command.handle_pr_dequeued(
                        REPO, 42, "alice", "gh-tok", "bk-tok", base_ref="main", **kwargs
                    )
                assert m_body is not None
                self.assertIn("Merged ([Build #17111]", m_body)
                self.assertFalse(any(m == "POST" for m, _, _ in m_calls))
                self.assertEqual(sum(1 for m, _, _ in m_calls if m == "PATCH"), 1)

        # Manual removal updates existing status comment quietly, or no-ops if absent.
        with self.subTest(case="manual_with_existing_comment"):
            fake_man, man_calls = self._mock_api(initial_comments=[dict(existing)])
            with mock.patch.object(ci_command, "_api_json", side_effect=fake_man):
                body = ci_command.handle_pr_dequeued(
                    REPO,
                    42,
                    "alice",
                    "gh-tok",
                    "bk-tok",
                    base_ref="main",
                    reason="MANUAL",
                )
            assert body is not None
            self.assertIn("Removed from the merge queue", body)
            self.assertFalse(any(m == "POST" for m, _, _ in man_calls))
            self.assertEqual(sum(1 for m, _, _ in man_calls if m == "PATCH"), 1)

        with self.subTest(case="manual_without_existing_comment"):
            fake_none, none_calls = self._mock_api()
            with mock.patch.object(ci_command, "_api_json", side_effect=fake_none):
                self.assertIsNone(
                    ci_command.handle_pr_dequeued(
                        REPO,
                        42,
                        "alice",
                        "gh-tok",
                        "bk-tok",
                        base_ref="main",
                        reason="MANUAL",
                    )
                )
            self.assertFalse(any(m in ("POST", "PATCH") for m, _, _ in none_calls))

    def test_pr_dequeued_ci_failure_sanitizes_filters_and_caps_jobs(self) -> None:
        existing = {
            "id": 55,
            "user": {"login": "github-actions[bot]"},
            "body": f"running\n\n{ci_command.MQ_STATUS_MARKER}",
        }
        jobs = [
            {
                "name": "v7x [General] <!<!---- torchtpu-mq-status ---->>",
                "state": "failed",
                "web_url": (
                    "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17089#job-1"
                ),
            },
            # Retried and soft-failed jobs must be ignored.
            {"name": "retried-flake", "state": "failed", "retried": True},
            {"name": "soft-warn", "state": "failed", "soft_failed": True},
            # Expired job with unsafe URL (no space, only ')') falls back to code span.
            {
                "name": "expired-step",
                "state": "expired",
                "web_url": "https://buildkite.com/bad)",
            },
            # URL containing '<' (no space) also falls back to code span.
            {
                "name": "angle-url-step",
                "state": "failed",
                "web_url": "https://buildkite.com/a<b",
            },
            # Non-buildkite URL falls back to code span.
            {
                "name": "evil-url-step",
                "state": "timed_out",
                "web_url": "https://evil.example/x",
            },
            {"name": "pre-commit", "state": "passed"},
        ]
        # Add 10 more failed jobs to verify _MAX_FAILED_JOBS_SHOWN cap (10 total).
        for i in range(10):
            jobs.append({"name": f"extra-fail-{i}", "state": "failed"})
        failed_build = {
            "number": 17089,
            "state": "failed",
            "web_url": "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17089",
            "jobs": jobs,
        }
        fake_f, f_calls = self._mock_api(
            active_builds=[failed_build], initial_comments=[dict(existing)]
        )
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_f):
            f_body = ci_command.handle_pr_dequeued(
                REPO,
                42,
                "alice",
                "gh-tok",
                "bk-tok",
                base_ref="main",
                reason="CI_FAILURE",
            )
        assert f_body is not None
        self.assertIn("@alice, removed from the merge queue (CI failed)", f_body)
        self.assertIn("[Build #17089](https://buildkite.com/", f_body)
        self.assertIn(
            "- [v7x (General) !!---- torchtpu-mq-status ----]"
            "(https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17089#job-1)",
            f_body,
        )
        self.assertNotIn("<!--", f_body)
        self.assertNotIn("-->", f_body)
        self.assertNotIn("retried-flake", f_body)
        self.assertNotIn("soft-warn", f_body)
        self.assertNotIn("pre-commit", f_body)
        self.assertIn("- `expired-step`", f_body)
        self.assertIn("- `angle-url-step`", f_body)
        self.assertIn("- `evil-url-step`", f_body)
        self.assertNotIn("https://evil.example", f_body)
        self.assertNotIn("https://buildkite.com/bad", f_body)
        bullet_lines = [line for line in f_body.splitlines() if line.startswith("- ")]
        self.assertEqual(len(bullet_lines), ci_command._MAX_FAILED_JOBS_SHOWN)
        patch_payloads = [p for m, _, p in f_calls if m == "PATCH"]
        self.assertEqual(len(patch_payloads), 1)
        self.assertIn("Evicted (CI failed)", patch_payloads[0]["body"])
        self.assertIn(
            "[Build #17089](https://buildkite.com/", patch_payloads[0]["body"]
        )
        self.assertEqual(sum(1 for m, _, _ in f_calls if m == "POST"), 1)

    def test_pr_dequeued_uses_newest_build_and_skips_bk_for_non_ci_reasons(
        self,
    ) -> None:
        # Newer running build ahead of older failed build must NOT blame the old one.
        builds = [
            {
                "number": 17200,
                "state": "running",
                "web_url": "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17200",
                "jobs": [],
            },
            {
                "number": 17100,
                "state": "failed",
                "web_url": "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/17100",
                "jobs": [{"name": "old-step", "state": "failed"}],
            },
        ]
        fake_t, _ = self._mock_api(active_builds=builds)
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_t):
            t_body = ci_command.handle_pr_dequeued(
                REPO,
                42,
                "alice",
                "gh-tok",
                "bk-tok",
                base_ref="main",
                reason="CI_TIMEOUT",
            )
        assert t_body is not None
        self.assertIn("Build #17200", t_body)
        self.assertNotIn("Build #17100", t_body)
        self.assertNotIn("old-step", t_body)

        # Non-CI reasons never query Buildkite and render clean reason labels.
        for reason, expected_substr in (
            ("MERGE_CONFLICT", "Rebase onto the latest target branch"),
            ("BRANCH_PROTECTIONS", "required reviews and status checks"),
            ("ROLL_BACK", "queue entry was rolled back"),
            ("UNKNOWN_WEIRD", "(unknown weird)"),
            ("", "(unknown reason)"),
        ):
            with self.subTest(reason=reason):
                fake_r, r_calls = self._mock_api(active_builds=builds)
                with mock.patch.object(ci_command, "_api_json", side_effect=fake_r):
                    body = ci_command.handle_pr_dequeued(
                        REPO,
                        42,
                        "alice",
                        "gh-tok",
                        "bk-tok",
                        base_ref="main",
                        reason=reason,
                    )
                assert body is not None
                self.assertIn(expected_substr, body)
                self.assertNotIn("(removed from the merge queue)", body)
                self.assertFalse(any(u.startswith(BK_URL) for _, u, _ in r_calls))

    def test_pr_dequeued_suppresses_bot_mentions_and_routes_canary(self) -> None:
        for label, author, is_bot in (
            ("is_bot_true", "renovate", True),
            ("bot_suffix", "dependabot[bot]", False),
        ):
            with self.subTest(case=label):
                fake_b, _ = self._mock_api()
                with mock.patch.object(ci_command, "_api_json", side_effect=fake_b):
                    body = ci_command.handle_pr_dequeued(
                        REPO,
                        42,
                        author,
                        "gh-tok",
                        "bk-tok",
                        base_ref="main",
                        reason="MERGE_CONFLICT",
                        is_bot=is_bot,
                    )
                assert body is not None
                self.assertNotIn(f"@{author}", body)

        # Inert before cutover on main, active on mq-canary (routing to canary URL).
        fake_inert, inert_calls = self._mock_api(base_ref="main")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_inert):
            self.assertIsNone(
                ci_command.handle_pr_enqueued(
                    REPO, 42, "gh-tok", "bk-tok", live=False, sleep_fn=lambda _: None
                )
            )
            self.assertIsNone(
                ci_command.handle_pr_dequeued(
                    REPO,
                    42,
                    "alice",
                    "gh-tok",
                    "bk-tok",
                    reason="CI_FAILURE",
                    live=False,
                )
            )
        self.assertFalse(any(m in ("POST", "PATCH") for m, _, _ in inert_calls))

        fake_canary, canary_calls = self._mock_api(base_ref="mq-canary")
        with mock.patch.object(ci_command, "_api_json", side_effect=fake_canary):
            enq = ci_command.handle_pr_enqueued(
                REPO,
                42,
                "gh-tok",
                "bk-tok",
                base_ref="mq-canary",
                live=False,
                poll_attempts=1,
            )
            deq = ci_command.handle_pr_dequeued(
                REPO,
                42,
                "alice",
                "gh-tok",
                "bk-tok",
                base_ref="mq-canary",
                reason="CI_FAILURE",
                live=False,
            )
        assert enq is not None and deq is not None
        bk_urls = [u for _, u, _ in canary_calls if "api.buildkite.com" in u]
        self.assertTrue(bk_urls)
        self.assertTrue(all("vllm-torchtpu-ci-mq-canary" in u for u in bk_urls))


if __name__ == "__main__":
    unittest.main()
