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
"""Fail unless CI passed a full nightly-style run of a commit.

    ci_gate.py <commit sha>

Reads the commit's GitHub statuses, which Buildkite posts for every build of
it, so no Buildkite token is needed on the release agent. Any one of these
vouches for a release, checked in this order:

1. The newest buildkite/vllm-torchtpu-nightly status is success. That
   aggregator passes only if its trigger steps, pinned to this commit and
   waiting for the result, saw the functional and performance builds pass.
2. The newest buildkite/vllm-torchtpu-functional status is success with a
   nightly unit-test step passed on v7x in that build, and the newest
   buildkite/vllm-torchtpu-performance status is success with a heavy perf
   step passed on v7x in that build.
3. The newest buildkite/vllm-torchtpu-ci status is success with both a nightly
   unit-test step and a heavy perf step passed on v7x in that build (the
   pipeline those two split from).

A step is matched on its status context after the build's context + "/": the
label with bootstrap.py's "v7x " prefix (tpu_generations.py), as GitHub names
it. A nightly unit-test step starts with V7X_UNIT_TESTS and contains "nightly"
(pipeline_tests.yml labels them "Unit Tests - ... (Nightly)"); a heavy perf
step starts with V7X_PERF and contains "nightly" (pipeline_perf.yml labels the
HEAVY_PERF steps "Perf...: Nightly ..."; the light ones aren't). So a
performance-only build can't stand in for the unit tests, a functional build
can't stand in for heavy perf, and a build that ran v6e alone
(CI_EXTRAS=tpu-v6e) or the CPU checks alone can't vouch at all.
tests/scripts/test_ci_gate.py reads those labels from the pipeline files, so
renaming them fails the test instead of silently changing what this accepts.
"""

import json
import sys
import urllib.error
import urllib.request

REPO = "vllm-project/vllm-torchtpu"
CONTEXT = "buildkite/vllm-torchtpu-ci"
NIGHTLY_CONTEXT = "buildkite/vllm-torchtpu-nightly"
FUNCTIONAL_CONTEXT = "buildkite/vllm-torchtpu-functional"
PERFORMANCE_CONTEXT = "buildkite/vllm-torchtpu-performance"
# How a v7x step's status context starts after the build's context + "/": its
# label with the "v7x " prefix, as GitHub names it.
V7X_STEP = "v7x-"
V7X_UNIT_TESTS = V7X_STEP + "unit-tests-"
V7X_PERF = V7X_STEP + "perf-"
UNIT_TESTS = "a nightly unit-test step"
HEAVY_PERF = "a heavy perf step"


def step_kind(name):
    """UNIT_TESTS or HEAVY_PERF for a step status name (the part after the
    build's context + "/"), else None."""
    if "nightly" not in name:
        return None
    if name.startswith(V7X_UNIT_TESTS):
        return UNIT_TESTS
    if name.startswith(V7X_PERF):
        return HEAVY_PERF
    return None


def statuses(sha):
    """Every status of the commit, newest first, across all pages."""
    out = []
    for page in range(1, 11):
        url = f"https://api.github.com/repos/{REPO}/commits/{sha}/statuses?per_page=100&page={page}"
        req = urllib.request.Request(
            url, headers={"Accept": "application/vnd.github+json"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            batch = json.load(resp)
        out += batch
        if len(batch) < 100:
            break
    return out


def _newest(all_statuses, context):
    return next((s for s in all_statuses if s["context"] == context), None)


def _check_build(sha, all_statuses, context, *, required=()):
    """(build URL, None) if the newest `context` build passed with a passed v7x
    step of each kind in `required` (UNIT_TESTS, HEAVY_PERF), else (None, the
    reason it doesn't)."""
    build = _newest(all_statuses, context)
    if build is None:
        return None, f"no {context} build of {sha}."
    print(f"{context}: {build['state']} ({build['target_url']})")
    if build["state"] != "success":
        return None, (
            f"the newest {context} build of {sha} is {build['state']}, not success."
        )
    if not required:
        return build["target_url"], None
    # Step statuses link to <build URL>#<job id>. Only the newest build's
    # steps count: a step that passed in another build of the commit (say a
    # failed NIGHTLY=1 one) says nothing about this build.
    latest = {}
    for s in all_statuses:
        if s["context"].startswith(context + "/") and (
            s.get("target_url") or ""
        ).startswith(build["target_url"] + "#"):
            latest.setdefault(s["context"], s)  # newest first, so the first one wins
    passed = {
        step_kind(c.removeprefix(context + "/"))
        for c, s in latest.items()
        if s["state"] == "success"
    }
    missing = [kind for kind in required if kind not in passed]
    print(f"{context}: required v7x steps missing: {missing or 'none'}")
    if missing:
        return None, (
            f"{context} passed on {sha}, but {' or '.join(missing)} didn't pass "
            "on v7x in that build."
        )
    return build["target_url"], None


def check(sha, all_statuses):
    """(build URL, None) if the statuses (newest first) vouch for a release,
    else (None, the reason they don't)."""
    reasons = []
    nightly_url, reason = _check_build(sha, all_statuses, NIGHTLY_CONTEXT)
    if nightly_url:
        return nightly_url, None
    if _newest(all_statuses, NIGHTLY_CONTEXT):
        reasons.append(reason)

    if _newest(all_statuses, FUNCTIONAL_CONTEXT) or _newest(
        all_statuses, PERFORMANCE_CONTEXT
    ):
        functional_url, reason = _check_build(
            sha, all_statuses, FUNCTIONAL_CONTEXT, required=(UNIT_TESTS,)
        )
        performance_url, perf_reason = _check_build(
            sha, all_statuses, PERFORMANCE_CONTEXT, required=(HEAVY_PERF,)
        )
        if functional_url and performance_url:
            return f"{functional_url} and {performance_url}", None
        reasons += [r for r in (reason, perf_reason) if r]

    url, reason = _check_build(
        sha, all_statuses, CONTEXT, required=(UNIT_TESTS, HEAVY_PERF)
    )
    if url:
        return url, None
    if reason.startswith(f"no {CONTEXT} build"):
        reason = (
            f"no {CONTEXT} build of {sha}. Run a full build first: "
            "vllm-torchtpu-nightly, vllm-torchtpu-functional and "
            "vllm-torchtpu-performance, or vllm-torchtpu-ci with NIGHTLY=1, "
            "on this commit."
        )
    elif "didn't pass on v7x" in reason:
        reason += (
            " Run it again with NIGHTLY=1 so the release is tested by the full suite."
        )
    return None, " ".join([*reasons, reason])


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: ci_gate.py <commit sha>")
    sha = sys.argv[1]
    try:
        all_statuses = statuses(sha)
    except urllib.error.HTTPError as e:
        sys.exit(f"ERROR: GitHub answered {e.code} for the statuses of {sha}.")
    url, reason = check(sha, all_statuses)
    if reason:
        sys.exit(f"ERROR: {reason}")
    print(url)


if __name__ == "__main__":
    main()
