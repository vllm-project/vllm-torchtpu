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
"""Annotate a vllm-torchtpu-nightly build with its children's failed jobs.

Step 3 of vllm-torchtpu-nightly (pipeline_nightly_qualify.yml). Reads this
build's trigger jobs from the Buildkite REST API, then each triggered
build (vllm-torchtpu-functional and vllm-torchtpu-performance), and
posts one annotation at the top of this build linking every failed job, so
an engineer can open its log and retry just that job without rebuilding the
image. Soft-fail jobs that failed are listed apart and do not fail the
nightly.

Needs a Buildkite API token with the read_builds scope in
NIGHTLY_READ_BUILDS_TOKEN; without it (a local run), it annotates a pointer to
the trigger tiles instead of failing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

API = "https://api.buildkite.com/v2"
CONTEXT = "nightly-failures"
# Not "broken": Buildkite gives that to jobs that never ran because a
# dependency failed, and listing them would bury the job that did fail.
_FAILED_STATES = frozenset({"failed", "timed_out", "expired"})
# The trigger steps whose child builds qualify the images
# (pipeline_nightly_qualify.yml). The build's other triggers - Docker Hub and
# the canaries, uploaded after a promotion - don't decide qualification.
QUALIFY_STEP_KEYS = frozenset({"qualify_functional", "qualify_performance"})
# The pipelines those triggers start, for a job the API gives no step key.
QUALIFY_PIPELINES = frozenset({"vllm-torchtpu-functional", "vllm-torchtpu-performance"})
# A Buildkite annotation body is capped at 1 MiB; this keeps it well under.
_MAX_JOBS_LISTED = 200

Fetch = Callable[[str], Any]


@dataclass
class ChildResult:
    """One triggered build and the jobs of it that failed."""

    label: str
    pipeline: str
    number: int | None
    state: str
    web_url: str
    failed: list[tuple[str, str]] = field(default_factory=list)
    soft_failed: list[tuple[str, str]] = field(default_factory=list)


def _job_name(job: Mapping[str, Any]) -> str:
    return str(job.get("name") or job.get("label") or job.get("step_key") or job["id"])


def failed_jobs(
    build: Mapping[str, Any],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the (name, web_url) of `build`'s failed script jobs.

    The first list holds the jobs that failed the build, the second the
    soft-fail jobs that failed. A retried job counts by its latest attempt:
    Buildkite marks the earlier attempts `retried`.
    """
    hard: list[tuple[str, str]] = []
    soft: list[tuple[str, str]] = []
    for job in build.get("jobs") or []:
        if job.get("type") != "script" or job.get("retried"):
            continue
        if job.get("state") not in _FAILED_STATES:
            continue
        entry = (_job_name(job), str(job.get("web_url") or build.get("web_url", "")))
        (soft if job.get("soft_failed") else hard).append(entry)
    return hard, soft


def _is_qualify_trigger(job: Mapping[str, Any]) -> bool:
    """Whether `job` is one of the two qualify triggers: by its step key, or,
    when the API leaves that out, by the pipeline its build runs in."""
    if job.get("step_key"):
        return job["step_key"] in QUALIFY_STEP_KEYS
    url = str((job.get("triggered_build") or {}).get("url", ""))
    return any(f"/pipelines/{slug}/builds/" in url for slug in QUALIFY_PIPELINES)


def collect(build: Mapping[str, Any], fetch: Fetch) -> list[ChildResult]:
    """Fetch the build triggered by each of `build`'s two qualify trigger jobs
    (functional and performance); every other trigger is skipped."""
    results: list[ChildResult] = []
    for job in build.get("jobs") or []:
        # A retried trigger step leaves its earlier attempt in the list, marked
        # `retried`; only the latest attempt's child build counts.
        if job.get("type") != "trigger" or job.get("retried"):
            continue
        if not _is_qualify_trigger(job):
            continue
        label = _job_name(job)
        triggered = job.get("triggered_build")
        pipeline = str((job.get("pipeline") or {}).get("slug") or label)
        if not triggered:
            results.append(
                ChildResult(label, pipeline, None, job.get("state", "not started"), "")
            )
            continue
        child = fetch(triggered["url"])
        hard, soft = failed_jobs(child)
        results.append(
            ChildResult(
                label=label,
                pipeline=str((child.get("pipeline") or {}).get("slug") or pipeline),
                number=child.get("number"),
                state=str(child.get("state", "")),
                web_url=str(child.get("web_url") or triggered.get("web_url", "")),
                failed=hard,
                soft_failed=soft,
            )
        )
    return results


def _job_lines(jobs: list[tuple[str, str]], budget: list[int]) -> list[str]:
    lines = []
    for name, url in jobs:
        if budget[0] <= 0:
            lines.append(f"- ... and {len(jobs) - len(lines)} more")
            break
        budget[0] -= 1
        safe = name.replace("[", "\\[").replace("]", "\\]")
        lines.append(f"- [{safe}]({url})")
    return lines


def render(results: list[ChildResult]) -> tuple[str, str]:
    """Return the annotation (style, markdown) for `results`."""
    if not results:
        return "warning", "No functional or performance build was triggered."
    failing = [r for r in results if r.state != "passed"]
    style = "error" if failing else "success"
    if failing:
        out = ["**Nightly qualification failed**; the images were not promoted.", ""]
    else:
        out = ["**Nightly qualification passed.**", ""]
    budget = [_MAX_JOBS_LISTED]
    for r in results:
        build = f"[{r.pipeline} #{r.number}]({r.web_url})" if r.web_url else r.pipeline
        out.append(f"#### {r.label}: {r.state} ({build})")
        if r.failed:
            out.append(f"{len(r.failed)} failed job(s):")
            out.extend(_job_lines(r.failed, budget))
        elif r.state != "passed":
            out.append("No failed job found; see the build.")
        if r.soft_failed:
            out.append(f"{len(r.soft_failed)} soft-failed job(s) (not blocking):")
            out.extend(_job_lines(r.soft_failed, budget))
        out.append("")
    return style, "\n".join(out).rstrip() + "\n"


def _fetcher(token: str) -> Fetch:
    def fetch(url: str) -> Any:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)

    return fetch


def _annotate(style: str, body: str) -> None:
    subprocess.run(
        ["buildkite-agent", "annotate", "--style", style, "--context", CONTEXT],
        input=body,
        text=True,
        check=True,
    )


def main(
    env: Mapping[str, str] | None = None,
    fetch: Fetch | None = None,
    annotate: Callable[[str, str], None] = _annotate,
) -> int:
    env = os.environ if env is None else env
    build_url = env.get("BUILDKITE_BUILD_URL", "this build")
    token = env.get("NIGHTLY_READ_BUILDS_TOKEN", "")
    if fetch is None and not token:
        annotate(
            "warning",
            "No NIGHTLY_READ_BUILDS_TOKEN, so the failed jobs are not listed here: "
            f"open the functional and performance trigger tiles of {build_url}.\n",
        )
        return 0
    if fetch is None:
        fetch = _fetcher(token)
    url = (
        f"{API}/organizations/{env['BUILDKITE_ORGANIZATION_SLUG']}"
        f"/pipelines/{env['BUILDKITE_PIPELINE_SLUG']}"
        f"/builds/{env['BUILDKITE_BUILD_NUMBER']}"
    )
    style, body = render(collect(fetch(url), fetch))
    print(body)
    annotate(style, body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
