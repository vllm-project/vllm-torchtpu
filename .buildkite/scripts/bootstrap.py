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
"""Bootstrap the Buildkite CI and dev pipelines, and expose the pinned vLLM ref.

CLI entry points (compatible with Python 3.10+ stdlib on `queue=cpu`):
- `bootstrap.py`: main CI pipeline bootstrap (invoked by `bootstrap.sh`).
- `bootstrap.py upload-stages [--fail-fast] <stage> [<stage> ...]`: upload `<stage>`
  and chain rest; `--fail-fast` makes their steps stop once the build fails.
- `bootstrap.py dev`: experimental dev pipeline bootstrap (`bootstrap_dev.sh`).
- `bootstrap.py vllm-pin`: print the pinned upstream vLLM ref from `pyproject.toml`.
- `bootstrap.py verified-key-prefix`: print the key prefix of the TPU generation whose
  nightly tests-lane steps a verified commit pair needs passed.
- `bootstrap.py tpu-shapes <generation>`: print a TPU generation's single- and
  multi-chip pod shapes, space-separated (upload_models_and_features.sh).
"""

from __future__ import annotations

import http.client
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import cap_pr_tpu_concurrency
import select_pr_tests
import tpu_generations

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_CREDENTIAL_HELPER = pathlib.Path("/etc/buildkite-agent/git-credential-github-app")
_GITHUB_API_URL = "https://api.github.com"

# Max TPU jobs one author's PR builds may have in flight on kube (~2 PRs at ~19
# jobs); extra jobs wait in Buildkite as `limited` and take no Kueue slot, while
# nightly, post-merge, and release builds run uncapped.
PR_TPU_JOBS_PER_AUTHOR = 40

_CI_MERGE_BOT_LOGIN = "github-actions[bot]"
# A merge-queue build that can't read the PR's /ci merge marker retries, then
# fails rather than drop the requested extras.
_MQ_EXTRAS_ATTEMPTS = 3
_MQ_EXTRAS_RETRY_SECONDS = 10
# History depths tried, in order, until a PR's merge-base with its base is found.
_PR_FETCH_DEPTHS = (20, 200, 1000)
# Build meta-data key holding the diff-aware selection record (the skipped
# steps among it), which `run_bootstrap` writes and every stage's upload reads.
_DIFF_AWARE_META = "diff-aware"
_LABEL_EXTRAS = {"run-perf-eval": "perf-eval", "run-full-ci": "nightly-suite"}
_PR_SUITE_LABELS = ("skip-tpu-ci", *_LABEL_EXTRAS)
# The TPU generation extras are not merge extras: their v6e steps are expected
# to fail, so a merge-queue build never runs them.
_VALID_CI_EXTRAS = frozenset(
    (*_LABEL_EXTRAS.values(), *tpu_generations.TPU_GENERATION_EXTRAS)
)
_VALID_MERGE_EXTRAS = frozenset((*_LABEL_EXTRAS.values(), "precheck-only"))
_CANARY_LEGS: dict[str, str] = {
    "torch-tpu": "torch-tpu",
    "torch_tpu": "torch-tpu",
    "tpu-sync": "tpu-sync",
    "tpu_sync": "tpu-sync",
    "tpu-sync-torch": "tpu-sync",
}


@dataclass(frozen=True)
class PipelineProfile:
    """Default suite, build kind, and canary role for a Buildkite pipeline slug."""

    default_suite: str | None = None
    build_kind: str | None = None
    uses_vllm_head: bool = False
    # Canonical leg ("torch-tpu" or "tpu-sync") published to Buildkite
    # meta-data (TORCHTPU_NIGHTLY_LEG) for setup_docker_env.sh.
    canary_leg: str | None = None
    # Tests the branch as it stands, like a nightly: never skipped for a
    # [skip ci] or docs-only last commit, with or without NIGHTLY=1.
    tests_whole_tree: bool = False


# Single mapping of the canary Buildkite pipeline slugs, and the functional and
# performance pipelines vllm-torchtpu-nightly triggers, to their default suite,
# build kind, and canary leg.
_PIPELINE_PROFILES: dict[str, PipelineProfile] = {
    "vllm-torchtpu-canary-vllm": PipelineProfile(
        default_suite="vllm-canary", build_kind="other", uses_vllm_head=True
    ),
    "vllm-torchtpu-canary-torchtpu": PipelineProfile(
        default_suite="default", build_kind="unclassed-nightly", canary_leg="torch-tpu"
    ),
    "vllm-torchtpu-canary-tpu-sync": PipelineProfile(
        default_suite="default", build_kind="unclassed-nightly", canary_leg="tpu-sync"
    ),
    "vllm-torchtpu-functional": PipelineProfile(
        default_suite="functional", tests_whole_tree=True
    ),
    "vllm-torchtpu-performance": PipelineProfile(
        default_suite="performance", tests_whole_tree=True
    ),
}
# Renamed canary pipelines: a build on an old slug fails, naming the new one,
# rather than running a plain suite unnoticed.
_RENAMED_PIPELINES: dict[str, str] = {
    "vllm-torchtpu-integration": "vllm-torchtpu-canary-vllm",
}
# CI_SUITE values that test the branch as it stands and, on main, run at the
# nightly class, as their pipelines (above) do.
_WHOLE_TREE_SUITES = frozenset({"functional", "performance"})
_PR_NUM_RE = re.compile(r"^[0-9]+$")
_CANONICAL_CI_PIPELINE_SLUG = "vllm-torchtpu-ci"
_FUNCTIONAL_PIPELINE_SLUG = "vllm-torchtpu-functional"
# Only these pipelines on main (or the main merge queue) upload results to
# Buildkite Test Engine (`tpu-ci`). Every other pipeline (vLLM / TorchTPU
# canaries, dev, mq-canary) and non-main/override build still gets `bktec`
# test splitting with `upload-results: false`.
_TEST_ENGINE_UPLOAD_PIPELINES = frozenset(
    {_CANONICAL_CI_PIPELINE_SLUG, _FUNCTIONAL_PIPELINE_SLUG}
)
TEST_ENGINE_UPLOAD_RESULTS_ENV = "CI_TEST_ENGINE_UPLOAD_RESULTS"
_MQ_BRANCH_PR_RE = re.compile(r"^gh-readonly-queue/.+/pr-([0-9]+)-[^/]+$")
_CI_MERGE_MARKER_RE = re.compile(
    r"^<!-- ?ci-merge-extras: ?([^\n>]*?) ?-->$", re.MULTILINE
)
_CI_MERGE_ACTOR_RE = re.compile(
    r"^<!-- ?ci-merge-actor: ?([A-Za-z0-9_.\[\]-]+) ?-->$", re.MULTILINE
)
_CI_MERGE_SHA_RE = re.compile(
    r"^<!-- ?ci-merge-sha: ?([0-9a-fA-F]{7,64}) ?-->$", re.MULTILINE
)


class BootstrapError(Exception):
    """Fatal configuration or git/pin lookup error that exits bootstrap with 1."""


def _env_or(env: Mapping[str, str], key: str, default: str) -> str:
    """Match bash `${VAR:-default}`: treat both unset and empty string as default."""
    val = env.get(key, "")
    return val if val else default


def _split_labels(raw: str) -> tuple[str, ...]:
    return tuple(item for item in raw.split(",") if item)


def _parse_ci_extras(raw: str) -> tuple[str, ...]:
    """Split CI_EXTRAS; raise BootstrapError for a name not in _VALID_CI_EXTRAS,
    or for more than one TPU generation extra."""
    extras = tuple(p.strip() for p in raw.split(",") if p.strip())
    bad_extra = next((e for e in extras if e not in _VALID_CI_EXTRAS), None)
    if bad_extra is not None:
        raise BootstrapError(
            f"ERROR: CI_EXTRAS names '{bad_extra}'; "
            f"valid extras are: {', '.join(sorted(_VALID_CI_EXTRAS))}"
        )
    picked = [e for e in tpu_generations.TPU_GENERATION_EXTRAS if e in extras]
    if len(picked) > 1:
        raise BootstrapError(
            f"ERROR: CI_EXTRAS names {_and_list(picked)}; name one at most"
        )
    return extras


def _and_list(items: Sequence[str]) -> str:
    """Join `items` as prose: "", "a", "a and b", "a, b and c"."""
    if not items:
        return ""
    return " and ".join(filter(None, (", ".join(items[:-1]), items[-1])))


def _lanes_phrase(lanes: Sequence[str]) -> str:
    """Name `lanes` as prose: "tests lane", "tests and perf lanes"."""
    return f"{_and_list(lanes)} lane{'s' if len(lanes) > 1 else ''}"


def resolve_canary_leg(
    env: Mapping[str, str], *, profile_leg: str | None = None
) -> str | None:
    """Resolve, normalize, and validate the wheel-canary leg (`torch-tpu`,
    `tpu-sync`, or `None`).

    Precedence:
    1. `TORCHTPU_NIGHTLY_LEG` env override (normalized via `_CANARY_LEGS`).
    2. `profile_leg` from `_PIPELINE_PROFILES` (`BUILDKITE_PIPELINE_SLUG`).
    3. `TORCH_TPU_VERSION_OVERRIDE` / `TPU_SYNC_TORCH_VERSION_OVERRIDE` (at most
       one may be set, and it must match an explicit or profile leg when set).
    4. `TORCHTPU_NIGHTLY=1` fallback -> `"torch-tpu"`.
    """
    torch_tpu_ver = env.get("TORCH_TPU_VERSION_OVERRIDE", "").strip()
    tpu_sync_ver = env.get("TPU_SYNC_TORCH_VERSION_OVERRIDE", "").strip()
    if torch_tpu_ver and tpu_sync_ver:
        raise BootstrapError(
            "ERROR: both TORCH_TPU_VERSION_OVERRIDE and "
            "TPU_SYNC_TORCH_VERSION_OVERRIDE are set; "
            "set only one version override per build"
        )
    raw_leg = env.get("TORCHTPU_NIGHTLY_LEG", "").strip()
    env_leg: str | None = None
    if raw_leg:
        env_leg = _CANARY_LEGS.get(raw_leg)
        if env_leg is None:
            raise BootstrapError(
                f"ERROR: unsupported TORCHTPU_NIGHTLY_LEG '{raw_leg}'; "
                "expected torch-tpu or tpu-sync"
            )
    leg = env_leg or profile_leg
    if torch_tpu_ver:
        if leg == "tpu-sync":
            raise BootstrapError(
                "ERROR: TORCH_TPU_VERSION_OVERRIDE is set, but selected "
                "canary leg is 'tpu-sync' (expected torch-tpu)"
            )
        return "torch-tpu"
    if tpu_sync_ver:
        if leg == "torch-tpu":
            raise BootstrapError(
                "ERROR: TPU_SYNC_TORCH_VERSION_OVERRIDE is set, but selected "
                "canary leg is 'torch-tpu' (expected tpu-sync)"
            )
        return "tpu-sync"
    if leg is not None:
        return leg
    if _env_or(env, "TORCHTPU_NIGHTLY", "0") == "1":
        return "torch-tpu"
    return None


@dataclass(frozen=True)
class BuildContext:
    """Immutable snapshot of the build environment read at startup."""

    branch: str
    commit: str
    message: str
    source: str
    tag: str
    pipeline_slug: str
    pull_request: str | None
    pr_base_branch: str
    labels: tuple[str, ...]
    author_email: str
    nightly_env: bool
    torchtpu_nightly_env: bool
    suite_override: str
    vllm_commit_override: str
    pr_tpu_concurrency_group_env: str
    canary_leg: str | None = None
    merge_queue_base_branch: str = ""
    merge_queue_base_commit: str = ""
    ci_run_tpu: bool = False
    ci_precheck: bool = False
    ci_pr_push_cpu_only: bool = False
    ci_extras: tuple[str, ...] = ()
    mq_extras: tuple[str, ...] = ()
    ci_image_override: str = ""
    base_image_override: str = ""

    @property
    def is_pr(self) -> bool:
        return self.pull_request is not None and not self.is_merge_queue

    @property
    def is_merge_queue(self) -> bool:
        return bool(self.merge_queue_base_branch)

    @property
    def is_ci_command(self) -> bool:
        return self.ci_precheck or self.ci_run_tpu

    @property
    def is_pr_like(self) -> bool:
        return self.is_pr or self.is_merge_queue or self.ci_run_tpu

    @property
    def merge_queue_pr_number(self) -> str | None:
        if self.pull_request and _PR_NUM_RE.match(self.pull_request):
            return self.pull_request
        match = _MQ_BRANCH_PR_RE.match(self.branch)
        return match.group(1) if match else None

    @property
    def is_post_merge(self) -> bool:
        return (
            not self.is_pr
            and not self.is_merge_queue
            and self.branch == "main"
            and self.source == "webhook"
        )

    @property
    def pipeline_profile(self) -> PipelineProfile | None:
        return _PIPELINE_PROFILES.get(self.pipeline_slug)

    @property
    def tests_whole_tree(self) -> bool:
        """A functional or performance build, by pipeline or by CI_SUITE: it
        tests the branch as it stands, like a nightly."""
        return self.suite_override in _WHOLE_TREE_SUITES or bool(
            self.pipeline_profile and self.pipeline_profile.tests_whole_tree
        )

    @property
    def is_vllm_canary(self) -> bool:
        return self.suite_override == "vllm-canary" or bool(
            self.pipeline_profile and self.pipeline_profile.uses_vllm_head
        )

    @property
    def is_torchtpu_canary(self) -> bool:
        return self.torchtpu_nightly_env or self.canary_leg is not None

    @property
    def is_oncall_fix(self) -> bool:
        return self.is_pr and "oncall-fix" in self.labels

    @property
    def is_release(self) -> bool:
        return (
            not self.is_pr
            and not self.is_merge_queue
            and bool(
                _RELEASE_TAG_RE.match(self.tag) or _RELEASE_BRANCH_RE.match(self.branch)
            )
        )

    def check_suite_labels(self) -> None:
        """Raise `BootstrapError` if mutually exclusive PR suite labels are set."""
        if not self.is_pr:
            return
        matches = [label for label in _PR_SUITE_LABELS if label in self.labels]
        if len(matches) > 1:
            joined = ", ".join(matches)
            raise BootstrapError(
                f"ERROR: PR labels {joined} are mutually exclusive. "
                "Remove all but one of skip-tpu-ci / run-perf-eval / "
                "run-full-ci in the **Labels** sidebar on the GitHub PR "
                "page, then retry the **Bootstrap Pipeline** step."
            )

    # Extras a PR-like build asked for, from whichever channel it came in on.
    @property
    def extras(self) -> frozenset[str]:
        if self.is_merge_queue:
            if _RELEASE_BRANCH_RE.match(self.merge_queue_base_branch):
                # releases always run the nightly suite
                return frozenset({"nightly-suite"})
            return frozenset(self.mq_extras)  # from the /ci merge marker
        from_labels = {
            _LABEL_EXTRAS[label] for label in self.labels if label in _LABEL_EXTRAS
        }
        return frozenset(self.ci_extras) | (from_labels if self.is_pr else set())

    # Whether this build runs TPU lanes at all.
    @property
    def runs_tpu(self) -> bool:
        if self.ci_precheck or "precheck-only" in self.extras:
            return False
        if self.is_merge_queue or self.ci_run_tpu:  # queue and /ci run always run TPU
            return True
        if "skip-tpu-ci" in self.labels:
            return False
        # after cutover, PR pushes are CPU-only except on releases/vX.Y.Z
        # (which stay off the merge queue during the main trial).
        return not (
            self.is_pr
            and self.ci_pr_push_cpu_only
            and not _RELEASE_BRANCH_RE.match(self.pr_base_branch)
        )

    # Whether this build runs pre-commit itself (pipeline_precommit.yml), so the
    # required Buildkite status covers it: always in the queue, and on PR and /ci
    # builds after cutover. Docs-only changes still get it.
    @property
    def runs_precommit(self) -> bool:
        return self.is_merge_queue or (
            self.ci_pr_push_cpu_only and (self.is_pr or self.is_ci_command)
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> BuildContext:
        suite_override = env.get("CI_SUITE", "").strip()
        if env.get("CI_LANES", "").strip() and not suite_override:
            raise BootstrapError(
                "ERROR: CI_LANES was removed; set CI_SUITE=<name> "
                f"(suites: {' '.join(SUITES)})"
            )
        if _env_or(env, "SKIP_TPU_CI", "0").strip() != "0":
            raise BootstrapError(
                "ERROR: SKIP_TPU_CI was removed; use the skip-tpu-ci PR label "
                "(or 'bootstrap.py upload-stages build,cpu')"
            )
        for shape_var in ("KUBE_SHAPE_SINGLE", "KUBE_SHAPE_MULTI"):
            if env.get(shape_var, "").strip():
                raise BootstrapError(
                    f"ERROR: {shape_var} was removed; each TPU generation brings "
                    "its own shapes. Set CI_EXTRAS="
                    f"{tpu_generations.TPU_ALL_EXTRA} to run every "
                    f"generation, or {tpu_generations.TPU_V6E_EXTRA} to run "
                    "v6e alone"
                )
        if suite_override == "integration":
            raise BootstrapError(
                "ERROR: CI_SUITE=integration was removed; set CI_SUITE=vllm-canary"
            )
        ci_extras = _parse_ci_extras(env.get("CI_EXTRAS", ""))
        pipeline_slug = env.get("BUILDKITE_PIPELINE_SLUG", "")
        if renamed_to := _RENAMED_PIPELINES.get(pipeline_slug):
            raise BootstrapError(
                f"ERROR: the {pipeline_slug} pipeline was renamed; run "
                f"{renamed_to} instead"
            )
        profile = _PIPELINE_PROFILES.get(pipeline_slug)
        canary_leg = resolve_canary_leg(
            env, profile_leg=profile.canary_leg if profile else None
        )
        pr_raw = _env_or(env, "BUILDKITE_PULL_REQUEST", "false")
        pull_request = None if pr_raw == "false" else pr_raw
        mq_base_branch = env.get("BUILDKITE_MERGE_QUEUE_BASE_BRANCH", "")
        ci_run_tpu = _env_or(env, "CI_RUN_TPU", "0") == "1"
        ci_precheck = _env_or(env, "CI_PRECHECK", "0") == "1"
        ci_pr_push_cpu_only = _env_or(env, "CI_PR_PUSH_CPU_ONLY", "0") == "1"
        # PR labels drive PR pushes only, and only until cutover. Merge-queue and
        # /ci builds name their extras explicitly (/ci merge marker, CI_EXTRAS).
        labels = (
            _split_labels(env.get("BUILDKITE_PULL_REQUEST_LABELS", ""))
            if (
                pull_request is not None
                and not mq_base_branch
                and not (ci_run_tpu or ci_precheck)
                and not ci_pr_push_cpu_only
            )
            else ()
        )
        author = _env_or(
            env,
            "BUILDKITE_BUILD_AUTHOR_EMAIL",
            _env_or(env, "BUILDKITE_BUILD_CREATOR_EMAIL", ""),
        )
        return cls(
            branch=env.get("BUILDKITE_BRANCH", ""),
            commit=_env_or(env, "BUILDKITE_COMMIT", "HEAD"),
            message=env.get("BUILDKITE_MESSAGE", ""),
            source=env.get("BUILDKITE_SOURCE", ""),
            tag=env.get("BUILDKITE_TAG", ""),
            pipeline_slug=pipeline_slug,
            pull_request=pull_request,
            pr_base_branch=_env_or(env, "BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main"),
            labels=labels,
            author_email=author,
            nightly_env=_env_or(env, "NIGHTLY", "0") == "1",
            torchtpu_nightly_env=_env_or(env, "TORCHTPU_NIGHTLY", "0") == "1",
            canary_leg=canary_leg,
            suite_override=suite_override,
            vllm_commit_override=env.get("VLLM_COMMIT_HASH_OVERRIDE", ""),
            pr_tpu_concurrency_group_env=env.get("PR_TPU_CONCURRENCY_GROUP", ""),
            merge_queue_base_branch=mq_base_branch,
            merge_queue_base_commit=env.get("BUILDKITE_MERGE_QUEUE_BASE_COMMIT", ""),
            ci_run_tpu=ci_run_tpu,
            ci_precheck=ci_precheck,
            ci_pr_push_cpu_only=ci_pr_push_cpu_only,
            ci_extras=ci_extras,
            ci_image_override=env.get("CI_IMAGE", ""),
            base_image_override=env.get("BASE_IMAGE_OVERRIDE", ""),
        )


def resolve_image_marker_prefix(ctx: BuildContext) -> str | None:
    """Resolve the immutable CI marker tag prefix (`main` or `None`).

    Published to Buildkite meta-data (`CI_IMAGE_MARKER_PREFIX`) for
    `setup_docker_env.sh` only on canonical `vllm-torchtpu-ci` `main` builds
    with no overrides or canaries. `setup_docker_env.sh` validates the resolved
    40-character lowercase hex commit SHA in the build job that names the tag.
    """
    if (
        ctx.pipeline_slug != _CANONICAL_CI_PIPELINE_SLUG
        or ctx.pull_request is not None
        or ctx.is_ci_command
        or ctx.is_merge_queue
        or ctx.tag
        or ctx.branch != "main"
        or ctx.ci_image_override
        or ctx.is_torchtpu_canary
        or ctx.is_vllm_canary
        or ctx.vllm_commit_override
    ):
        return None
    return "main"


def should_upload_test_results(ctx: BuildContext) -> bool:
    """Whether `bktec` should upload test results to Buildkite Test Engine (`tpu-ci`).

    Allowlist only canonical `main` and `main` merge-queue builds without
    canaries or version/commit/image overrides so vLLM-HEAD / TorchTPU
    canaries, PR branch builds, and custom-override runs still get `bktec`
    shard splitting without polluting `tpu-ci` flakiness or timing data:
    - `vllm-torchtpu-ci` on `main` or a `main` merge-queue branch, with no
      PR/command/tag/canary/commit/image overrides.
    - `vllm-torchtpu-functional` on `main`, with no PR/command/tag/canary/
      commit/base-image overrides (`vllm-torchtpu-nightly` always passes the
      candidate `main` `CI_IMAGE` digest into `vllm-torchtpu-functional`).
    """
    if (
        ctx.pipeline_slug not in _TEST_ENGINE_UPLOAD_PIPELINES
        or ctx.is_pr
        or ctx.is_ci_command
        or ctx.tag
        or ctx.is_torchtpu_canary
        or ctx.is_vllm_canary
        or ctx.vllm_commit_override
        or ctx.base_image_override
    ):
        return False
    if ctx.pipeline_slug == _CANONICAL_CI_PIPELINE_SLUG:
        if ctx.ci_image_override:
            return False
        if ctx.is_merge_queue:
            return ctx.merge_queue_base_branch == "main"
        return ctx.branch == "main"
    return not ctx.is_merge_queue and ctx.branch == "main"


@dataclass(frozen=True)
class Suite:
    """What a build runs. Each lane is .buildkite/pipeline_<lane>.yml.
    Stage N+1 is uploaded only after every step of stage N has passed;
    a one-stage suite uploads everything at once."""

    name: str
    about: str
    stages: tuple[tuple[str, ...], ...]
    nightly: bool = False
    # Whether the heavy perf/eval steps of pipeline_perf.yml run (HEAVY_PERF);
    # None follows the build's NIGHTLY.
    heavy_perf: bool | None = None

    @property
    def lanes(self) -> tuple[str, ...]:
        """Every lane of the suite, in stage order."""
        return tuple(lane for stage in self.stages for lane in stage)


# Stage 0: the image builds, the CPU checks and the test wheels. cpu steps wait
# on build_docker themselves, and so does build_wheels' last step, the smoke
# test. That step holds a TPU chip, the only one of this stage that does, and
# runs only where runs_wheel_smoke_test says (RUN_WHEEL_SMOKE_TEST). No step of
# another lane depends on build_wheels.
_CPU_STAGE = ("build", "cpu", "build_wheels")
_DEFAULT_TPU = ("tests", "integration", "verify")
_FULL_TPU = ("tests", "integration", "perf", "verify")
_ALL_LANES = (*_CPU_STAGE, *_FULL_TPU)

# Builds that don't wait for stage 0: everything is one stage.
SUITES: dict[str, Suite] = {
    s.name: s
    for s in (
        Suite(
            "default",
            "CPU checks, test wheels, TPU tests, integration, verify (no perf)",
            stages=((*_CPU_STAGE, *_DEFAULT_TPU),),
        ),
        Suite(
            "full",
            "every lane, including perf (nightly and release builds)",
            stages=(_ALL_LANES,),
            nightly=True,
        ),
        Suite(
            "perf",
            "image build and perf/eval only",
            stages=(("build", "perf"),),
        ),
        Suite(
            "functional",
            "CPU checks, test wheels, TPU tests, integration, and verify with"
            " nightly tests (no perf)",
            stages=((*_CPU_STAGE, *_DEFAULT_TPU),),
            nightly=True,
        ),
        Suite(
            "performance",
            "image build and every perf/eval step, light and heavy",
            stages=(("build", "perf"),),
            heavy_perf=True,
        ),
        Suite(
            "vllm-canary",
            "full suite against vLLM HEAD, then LKG promotion",
            # pipeline_promote.yml's own `wait` holds it until the tests finish
            stages=((*_ALL_LANES, "promote"),),
        ),
    )
}

# Two-stage PR suites (plus cpu-only). `run-perf-eval` and `run-full-ci` share
# `_FULL_TPU`; `pr+full` also sets `NIGHTLY=1` via `Suite.nightly`.
_PR_SUITES: dict[str, Suite] = {
    "cpu-only": Suite(
        "pr+cpu-only",
        "CPU checks and test wheels only, no TPU",
        stages=(_CPU_STAGE,),
    ),
    "pr": Suite(
        "pr",
        "PR: TPU waits for the CPU checks and the test wheels",
        stages=(_CPU_STAGE, _DEFAULT_TPU),
    ),
    "pr+perf": Suite(
        "pr+perf-eval",
        "PR: TPU and perf/eval wait for the CPU checks and the test wheels",
        stages=(_CPU_STAGE, _FULL_TPU),
    ),
    "pr+full": Suite(
        "pr+nightly-suite",
        "PR: full nightly suite waits for the CPU checks and the test wheels",
        stages=(_CPU_STAGE, _FULL_TPU),
        nightly=True,
    ),
}


def choose_suite(ctx: BuildContext) -> Suite:
    """Return the `Suite` for `ctx`; `CI_SUITE` takes precedence."""
    if ctx.suite_override:
        if ctx.suite_override not in SUITES:
            raise BootstrapError(
                f"ERROR: unknown CI_SUITE '{ctx.suite_override}'; "
                f"suites are: {' '.join(SUITES)}"
            )
        return SUITES[ctx.suite_override]
    ctx.check_suite_labels()
    if not ctx.runs_tpu:
        return _PR_SUITES["cpu-only"]
    if ctx.pipeline_profile and ctx.pipeline_profile.default_suite:
        return SUITES[ctx.pipeline_profile.default_suite]
    if ctx.is_pr_like:
        if "nightly-suite" in ctx.extras:
            return _PR_SUITES["pr+full"]
        if "perf-eval" in ctx.extras:
            return _PR_SUITES["pr+perf"]
        return _PR_SUITES["pr"]
    return SUITES["full"] if ctx.nightly_env or ctx.is_release else SUITES["default"]


def runs_wheel_smoke_test(ctx: BuildContext, suite: Suite) -> bool:
    """Whether the build runs the wheel smoke test (pipeline_build_wheels.yml).
    .buildkite/README.md states the rule."""
    lanes = suite.lanes
    if "build_wheels" not in lanes:
        return False  # no wheel lane, so no smoke test step
    if all(lane in _CPU_STAGE for lane in lanes):
        return False  # no TPU lanes: the build holds no chip
    if "promote" in lanes:
        return True  # pipeline_promote.yml waits for it before the vLLM pin moves
    # release/ci_gate.py takes a nightly-suite build of any branch. A release
    # branch's merge queue is one (BuildContext.extras).
    if ctx.nightly_env or suite.nightly:
        return True
    return not ctx.is_pr_like and (ctx.branch == "main" or ctx.is_release)


def tpu_generations_note(ctx: BuildContext, suite: Suite) -> str | None:
    """Check the build's TPU generation extra; return its annotation, if any.

    Without one a lane runs DEFAULT_TPU_GENERATIONS; TPU_ALL_EXTRA
    adds every other generation the lane lists, and TPU_V6E_EXTRA runs v6e
    alone (see upload_generations).

    Raises BootstrapError on a merge-queue, release or vLLM-canary build, whose
    failures block a merge, a release (release/ci_gate.py) or the LKG
    promotion (pipeline_promote.yml's `wait`), since v6e's steps do not pass
    yet and are not soft_fail; when no lane of the build can use the extra; or
    when it leaves out VERIFIED_TPU_GENERATION on a build that runs the nightly
    report, which waits on that generation's steps. Returns None when the
    build names no such extra or it changes nothing.
    """
    gens = tpu_generations
    name = next((e for e in gens.TPU_GENERATION_EXTRAS if e in ctx.extras), None)
    if name is None:
        return None
    # A merge-queue build's extras come from its /ci merge marker, which cannot
    # name this one; checked anyway, so the rule does not rest on that.
    if ctx.is_merge_queue or ctx.is_release or ctx.is_vllm_canary:
        raise BootstrapError(
            f"ERROR: the {name} extra runs TPU {gens.TPU_V6E.name} steps, which "
            "do not pass yet and are not soft_fail; it is refused on a "
            "merge-queue, release or vLLM-canary build"
        )
    files = gens.TPU_GENERATION_FILES
    lanes = suite.lanes
    # Each lane of the build in TPU_GENERATION_FILES, with the generations its
    # file lists.
    in_build = {
        lane: listed
        for lane in lanes
        if (listed := files.get(f".buildkite/pipeline_{lane}.yml"))
    }
    if not in_build:
        per_generation = [pathlib.Path(p).stem.removeprefix("pipeline_") for p in files]
        raise BootstrapError(
            f"ERROR: the {name} extra picks the TPU generations of the "
            f"{_lanes_phrase(per_generation)}, and this build runs none"
        )
    picked = {
        lane: gens.picked_generations(listed, ctx.extras)
        for lane, listed in in_build.items()
    }
    # pipeline_verify.yml runs the nightly report on a NIGHTLY=1 or tag build.
    runs_report = "verify" in lanes and (
        ctx.nightly_env or suite.nightly or ctx.is_release or bool(ctx.tag)
    )
    verified = gens.VERIFIED_TPU_GENERATION
    if runs_report and any(verified not in p for p in picked.values()):
        raise BootstrapError(
            f"ERROR: the {name} extra leaves out TPU {verified.name}, whose "
            "steps the nightly report of this NIGHTLY=1 or release build waits "
            f"on; use {gens.TPU_ALL_EXTRA} instead"
        )
    defaults = gens.DEFAULT_TPU_GENERATIONS
    if name == gens.TPU_V6E_EXTRA:
        runs = [lane for lane, p in picked.items() if p != tuple(defaults)]
        if not runs:
            return None
        return (
            f"Runs only the TPU {gens.TPU_V6E.name} steps of the "
            f"{_lanes_phrase(runs)} (extra `{name}`)."
        )
    extra = list(
        dict.fromkeys(gen for p in picked.values() for gen in p if gen not in defaults)
    )
    if not extra:
        return None
    runs = [lane for lane, p in picked.items() if any(g in p for g in extra)]
    return (
        f"Also runs the TPU {_and_list([g.name for g in extra])} steps of the "
        f"{_lanes_phrase(runs)} (extra `{name}`)."
    )


# Build kind -> (Buildkite job priority, Kueue workload priority class).
# A kube step waits twice. First for a Buildkite agent pod: the fleet runs a
# fixed number at once, pods that wait for TPU chips count, and Buildkite fills
# free ones by job priority. Then for TPU chips, which Kueue hands out by class.
# The nightly on main ties with this repo's pull requests at both: the
# pre-merge job priority, and the fleet's `nightly` Kueue class, which the
# tpu-inference nightly is meant to share. Equal priorities go in order of age,
# so the nightly waits for the pull requests already queued and not for the
# ones submitted after it. Lower at either step, it waits behind every pull
# request until its jobs expire or the launcher's queue limit fails them.
# A NIGHTLY=1 build off main (a release gate, a manual full suite) and the
# torch-tpu and tpu-sync canaries are unclassed, at the lowest job priority.
PRIORITIES: dict[str, tuple[int, str | None]] = {
    "oncall-fix": (12, "oncall-fix"),
    "post-merge": (11, "post-merge"),
    "pre-merge": (6, "pre-merge"),
    "other": (2, None),
    "nightly": (6, "nightly"),
    "unclassed-nightly": (1, None),
}


def build_kind(ctx: BuildContext) -> str:
    """Classify the build into one of the `PRIORITIES` keys."""
    if ctx.is_torchtpu_canary:
        return "unclassed-nightly"
    if ctx.nightly_env:
        return "nightly" if ctx.branch == "main" else "unclassed-nightly"
    if ctx.is_oncall_fix:
        return "oncall-fix"
    if ctx.is_pr or ctx.is_ci_command:
        return "pre-merge"
    if ctx.tests_whole_tree:
        # As for NIGHTLY=1 above: only main's get the nightly class.
        return "nightly" if ctx.branch == "main" else "unclassed-nightly"
    if ctx.pipeline_profile and ctx.pipeline_profile.build_kind:
        return ctx.pipeline_profile.build_kind
    if ctx.is_vllm_canary:
        return "other"
    if ctx.branch == "main" or ctx.is_merge_queue:
        return "post-merge"
    return "other"


# The lanes whose steps record which code they run in a Nightly of main
# (records_diff_aware). Never perf: recording would skew its numbers.
DIFF_AWARE_RECORD_LANES = frozenset({"tests", "integration"})
# Set on each of those steps; kubernetes/run.sh, single_host_engine.sh and
# multihost_entry.sh record when it is 1.
_DIFF_AWARE_RECORD_ENV = "CI_DIFF_AWARE_RECORD"


def records_diff_aware(ctx: BuildContext) -> bool:
    """Whether this build's DIFF_AWARE_RECORD_LANES steps record which code
    they run (.buildkite/README.md, "Recording which code each step runs").

    Only a Nightly of main as it stands: the scheduled NIGHTLY=1 build or a
    functional build. Not a pull-request-like build, a vLLM canary, or one
    that tests another vLLM commit, whose recordings would describe other code.
    """
    return (
        build_kind(ctx) == "nightly"
        and not ctx.is_pr_like
        and not ctx.is_vllm_canary
        and not ctx.vllm_commit_override
    )


# The step that builds diff-aware selection's step -> code map from a build's
# recordings and publishes it (scripts/diff_aware/publish_map.sh), and where it
# publishes: <dir>/<commit>.json, and <dir>/latest.json only for a commit on
# main and unless that already names a newer commit (never back to an older
# one). Milestone 3's selector reads latest.json.
_DIFF_AWARE_MAP_STEP_KEY = "diff_aware_map"
DIFF_AWARE_MAP_GCS_DIR = "gs://tpu-commons-ci/diff-aware/maps"
# One map step at a time across builds, so two of them never race on reading
# and writing latest.json (as the promote step's concurrency_group does).
_DIFF_AWARE_MAP_CONCURRENCY_GROUP = "vllm-torchtpu-diff-aware-map"


def diff_aware_map_step(recorded_keys: Collection[str]) -> dict[str, Any]:
    """The map step: it runs once every step in `recorded_keys` has ended,
    whatever their outcome, and only warns if it fails.

    It waits on exactly the steps that recorded and will run (_recorded_keys
    leaves out a step whose `if` is plainly false), so nothing here lists them.
    """
    return {
        "label": ":world_map: Diff-aware step -> code map",
        "key": _DIFF_AWARE_MAP_STEP_KEY,
        "depends_on": sorted(set(recorded_keys)),
        "allow_dependency_failure": True,
        "soft_fail": True,
        "agents": {"queue": "cpu"},
        "timeout_in_minutes": 30,
        "concurrency": 1,
        "concurrency_group": _DIFF_AWARE_MAP_CONCURRENCY_GROUP,
        # Whichever build's map step is ready runs first: an earlier build's
        # step still waiting on its tests never holds up a later one, and
        # publish_map.sh never moves latest.json back to an older commit.
        "concurrency_method": "eager",
        # A lost agent (exit -1) retries, as the stage uploader does. A job
        # that timed out or was cancelled also ends with exit -1, but with
        # signal_reason cancel; that rule comes first, so it never retries.
        "retry": {
            "automatic": [
                {"exit_status": -1, "signal_reason": "cancel", "limit": 0},
                {"exit_status": -1, "limit": 2},
            ]
        },
        "env": {"DIFF_AWARE_MAP_GCS_DIR": DIFF_AWARE_MAP_GCS_DIR},
        # The script's own limit, below timeout_in_minutes: a hung download
        # or build ends with timeout's exit status, a failure soft_fail
        # covers, rather than a Buildkite timeout.
        "command": (
            "timeout --kill-after=1m 25m bash "
            ".buildkite/scripts/diff_aware/publish_map.sh"
        ),
    }


# Commit-message, merged-PR, release, and vLLM-pin patterns. Which files count
# as docs is select_pr_tests.DOCS_RE, which diff-aware selection also reads.
_SKIP_CI_RE = re.compile(r"\[(skip\sci|ci\sskip)\]")
# "1" or "0", read at upload by the `if` of the experimental model-folder PR
# steps; .buildkite/README.md ("Lanes, labels, and scheduling") has the rules.
EXPERIMENTAL_MODELS_ENV = "CI_EXPERIMENTAL_MODEL_TESTS"
# The pipeline files that define those steps: a change to them runs the steps.
_EXPERIMENTAL_MODEL_PIPELINES = frozenset(
    {".buildkite/pipeline_cpu.yml", ".buildkite/pipeline_tests.yml"}
)
_MERGED_PR_RE = re.compile(r"\(#([0-9]+)\)$")
# Keep in sync with .buildkite/pipeline_verify.yml and
# RELEASE_TAG_REGEX in .buildkite/release/lib.sh.
_RELEASE_TAG_RE = re.compile(r"^v?[0-9]+(\.[a-zA-Z0-9]+)*([a-zA-Z]+[0-9]*)?$")
# Keep in sync with RELEASE_BRANCH_REGEX in .buildkite/release/lib.sh.
_RELEASE_BRANCH_RE = re.compile(
    r"^releases/v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
)
_VLLM_PIN_RE = re.compile(
    r".*vllm @ git\+https://github\.com/vllm-project/vllm\.git@([a-zA-Z0-9.-]+).*"
)
_MISSING_VLLM_PIN_ERROR = (
    "ERROR: vLLM commit hash is missing from pyproject.toml. "
    "Cannot proceed without a pinned hash."
)


def has_skip_ci_marker(message: str) -> bool:
    """Return True if the commit message contains `[skip ci]` or `[ci skip]`."""
    return bool(_SKIP_CI_RE.search(message))


def only_docs_changed(files: Sequence[str]) -> bool:
    """Return True when `files` is non-empty and every path is non-code/docs."""
    return bool(files) and all(select_pr_tests.is_docs_file(path) for path in files)


def touches_experimental_models(files: Sequence[str]) -> bool:
    """Return True when the experimental model-folder steps should run.

    That is when any of `files` is experimental model-folder code
    (`select_pr_tests.is_experimental_model_file`) or a pipeline file that
    defines those steps.
    """
    return any(
        select_pr_tests.is_experimental_model_file(path)
        or path in _EXPERIMENTAL_MODEL_PIPELINES
        for path in files
    )


def parse_merged_pr_number(message: str) -> str | None:
    """Extract trailing `(#123)` PR number from the first line of a squash commit."""
    first_line = message.splitlines()[0] if message else ""
    match = _MERGED_PR_RE.search(first_line)
    return match.group(1) if match else None


def parse_pinned_vllm_commit(pyproject_text: str) -> str:
    """Extract the pinned upstream vLLM ref from `pyproject.toml`."""
    for line in pyproject_text.splitlines():
        match = _VLLM_PIN_RE.match(line)
        if match:
            return match.group(1)
    raise BootstrapError(_MISSING_VLLM_PIN_ERROR)


def read_pinned_vllm_commit(repo_root: pathlib.Path = _REPO_ROOT) -> str:
    """Read `pyproject.toml` under `repo_root` and return the pinned vLLM ref."""
    pyproject_path = repo_root / "pyproject.toml"
    try:
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BootstrapError(f"ERROR: could not read {pyproject_path}: {exc}") from exc
    return parse_pinned_vllm_commit(pyproject_text)


def parse_merge_queue_comments_page(
    items: object, *, head_sha: str = ""
) -> tuple[bool, tuple[str, ...], str]:
    """Extract the last valid `/ci merge` bot marker from a comments page."""
    if not isinstance(items, list):
        raise ValueError("unexpected GitHub comments payload")
    found, latest_extras, latest_actor = False, (), ""
    for c in items:
        user = c.get("user") if isinstance(c, dict) else None
        body = c.get("body") if isinstance(c, dict) else None
        if (
            not isinstance(user, dict)
            or user.get("type") != "Bot"
            or user.get("login") != _CI_MERGE_BOT_LOGIN
            or not isinstance(body, str)
        ):
            continue
        actor_m = _CI_MERGE_ACTOR_RE.search(body)
        c_actor = actor_m.group(1) if actor_m else ""
        sha_m = _CI_MERGE_SHA_RE.search(body)
        c_sha = sha_m.group(1) if sha_m else ""
        for match in _CI_MERGE_MARKER_RE.finditer(body):
            parts = tuple(p.strip() for p in match.group(1).split(",") if p.strip())
            if bad := [p for p in parts if p not in _VALID_MERGE_EXTRAS]:
                raise ValueError(f"unknown extra {bad[0]!r}")
            if "precheck-only" in parts and len(parts) > 1:
                raise ValueError("precheck-only cannot be combined with other extras")
            if parts and (not c_actor or not c_sha or (head_sha and c_sha != head_sha)):
                continue
            found, latest_extras, latest_actor = (
                True,
                parts,
                (c_actor if parts else ""),
            )
    return found, latest_extras, latest_actor


def prepare_upload_yaml(
    raw_yaml: str,
    *,
    job_priority: int,
    nightly: bool,
    heavy_perf: bool | None = None,
) -> str:
    """Prepend `priority:` and substitute the build.env flags bootstrap sets.

    `heavy_perf` of None follows `nightly`.
    """
    # build.env("NIGHTLY") is evaluated by Buildkite against the build's initial
    # environment, so a NIGHTLY=1 set by bootstrap (for the run-full-ci label)
    # never reaches it unless substituted before upload.
    body = raw_yaml.replace('build.env("NIGHTLY")', '"1"') if nightly else raw_yaml
    # Bootstrap decides HEAVY_PERF from the suite, so it is always substituted.
    heavy = nightly if heavy_perf is None else heavy_perf
    body = body.replace('build.env("HEAVY_PERF")', '"1"' if heavy else '"0"')
    return f"priority: {job_priority}\n{body}"


# ---------------------------------------------------------------------------
# Subprocess & GitHub helpers (monkeypatched in tests)
# ---------------------------------------------------------------------------


def _agent(
    *args: str,
    input_text: str | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: pathlib.Path = _REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    """Run `buildkite-agent` with the given arguments."""
    return subprocess.run(
        ["buildkite-agent", *args],
        cwd=cwd,
        env=env,
        input=input_text,
        stdout=(
            subprocess.PIPE
            if "--dry-run" in args or args[:2] == ("meta-data", "get")
            else None
        ),
        text=True,
        check=check,
    )


def _git(
    *args: str,
    check: bool = False,
    env: Mapping[str, str] | None = None,
    cwd: pathlib.Path = _REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    """Run a `git` command and capture stdout."""
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL if args[:1] in (("diff",), ("merge-base",)) else None,
        text=True,
        check=check,
    )


def _diff_names(*diff_specs: Sequence[str], env: Mapping[str, str]) -> list[str]:
    for args in diff_specs:
        # --no-renames lists a moved file's old path too, so moving a file out
        # of shared code still counts as a change to shared code.
        diff = _git("diff", "--name-only", "--no-renames", *args, env=env)
        if diff.returncode == 0 and (
            files := [line for line in diff.stdout.splitlines() if line]
        ):
            return files
    return []


def _pr_changed_files(ctx: BuildContext, *, env: Mapping[str, str]) -> list[str]:
    """Files the build's commit changes since it left its PR base branch.

    For a PR build, and for a `/ci run` build's diff-aware selection.
    """
    base_ref = f"origin/{ctx.pr_base_branch}"
    # A shallow fetch misses the merge-base of a PR that is many commits
    # behind its base, and `base...commit` then fails. Fetch deeper until
    # git finds it. Without a merge-base, run everything: diffing only the
    # head commit would treat a multi-commit PR whose last commit is
    # docs-only as a docs-only change.
    for depth in _PR_FETCH_DEPTHS:
        if (
            _git(
                "fetch",
                "origin",
                ctx.pr_base_branch,
                f"--depth={depth}",
                "--quiet",
                env=env,
            ).returncode
            != 0
        ):
            print("Base fetch failed")
        _git("fetch", "origin", ctx.commit, f"--depth={depth}", "--quiet", env=env)
        if _git("merge-base", base_ref, ctx.commit, env=env).returncode == 0:
            break
        print(f"No merge-base with {base_ref} at depth {depth}")
    else:
        print(f"No merge-base with {base_ref}; running the full build")
        return []
    if files := _diff_names([f"{base_ref}...{ctx.commit}"], env=env):
        return files
    tree = _git(
        "diff-tree",
        "--no-commit-id",
        "--name-only",
        "-r",
        "-m",
        ctx.commit,
        check=True,
        env=env,
    )
    return [line for line in tree.stdout.splitlines() if line]


def _changed_files(ctx: BuildContext, *, env: Mapping[str, str]) -> list[str]:
    """Return files changed by a PR, merge-queue, or non-scheduled commit build."""
    if ctx.is_ci_command:
        return []
    if ctx.is_merge_queue:
        if ctx.merge_queue_base_commit:
            diff_base = ctx.merge_queue_base_commit
            fetch_ok = (
                _git(
                    "fetch", "origin", diff_base, "--depth=20", "--quiet", env=env
                ).returncode
                == 0
            )
        else:
            base = ctx.merge_queue_base_branch
            diff_base = f"origin/{base}"
            ref = f"+refs/heads/{base}:refs/remotes/origin/{base}"
            fetch_ok = (
                _git(
                    "fetch", "origin", ref, "--depth=20", "--quiet", env=env
                ).returncode
                == 0
                or _git(
                    "fetch", "origin", base, "--depth=20", "--quiet", env=env
                ).returncode
                == 0
            )
        if not fetch_ok:
            print("Base fetch failed; running full merge-queue gate")
            return []
        _git("fetch", "origin", ctx.commit, "--depth=20", "--quiet", env=env)
        if files := _diff_names(
            [f"{diff_base}...{ctx.commit}"], [diff_base, ctx.commit], env=env
        ):
            return files
        print("Merge-queue diff failed or empty; running full merge-queue gate")
        return []
    if ctx.is_pr:
        print(f"PR detected. Target branch: {ctx.pr_base_branch}")
        return _pr_changed_files(ctx, env=env)

    if ctx.source != "schedule" and not (
        ctx.nightly_env
        or ctx.is_torchtpu_canary
        or ctx.is_vllm_canary
        or ctx.tests_whole_tree
    ):
        # Any other build is of a commit, which on main is the squash merge of
        # one PR, so its diff against its parent is the whole change. Not a
        # scheduled or nightly-flagged build: nightlies test main as it stands,
        # whatever its last commit touched.
        _git("fetch", "origin", ctx.commit, "--depth=2", "--quiet", env=env)
        return _diff_names([f"{ctx.commit}^", ctx.commit], env=env)

    return []


def _github_app_token(*, env: Mapping[str, str] | None = None) -> str | None:
    if not _CREDENTIAL_HELPER.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(_CREDENTIAL_HELPER), "get"],
            cwd=_REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("password="):
            token = line.removeprefix("password=").strip()
            if token:
                return token
    return None


def _github_get(path: str, *, token: str | None) -> str:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    url = (
        f"{_GITHUB_API_URL.rstrip('/')}/repos/"
        f"vllm-project/vllm-torchtpu/{path.lstrip('/')}"
    )
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=10
    ) as resp:
        return resp.read().decode("utf-8")


def _github_labels(
    pr_number: str, *, env: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Read labels of a merged PR from GitHub; return `()` on any failure."""
    try:
        items = json.loads(
            _github_get(
                f"issues/{pr_number}/labels",
                token=_github_app_token(env=env),
            )
        )
    except (
        OSError,
        urllib.error.URLError,
        http.client.HTTPException,
        ValueError,
    ):
        return ()
    if not isinstance(items, list):
        return ()
    return tuple(
        item["name"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    )


def _format_request_error(exc: BaseException) -> str:
    msg = (
        f"HTTP {exc.code} {exc.reason}"
        if isinstance(exc, urllib.error.HTTPError)
        else str(exc)
    )
    return " ".join(msg.split()) or "HTTP request failed"


def _merge_queue_pr_extras(
    pr_number: str, *, env: Mapping[str, str] | None = None
) -> tuple[tuple[str, ...], str, str | None]:
    """Return `(extras, actor, error)` from `/ci merge` bot markers on `pr_number`."""
    token = _github_app_token(env=env)
    use_auth = token is not None

    def _fetch(path: str) -> tuple[str | None, str | None]:
        nonlocal use_auth
        try:
            return _github_get(path, token=token if use_auth else None), None
        except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            if not use_auth:
                return None, _format_request_error(exc)
            use_auth = False
            try:
                return _github_get(path, token=None), None
            except (
                OSError,
                urllib.error.URLError,
                http.client.HTTPException,
            ) as fallback_exc:
                return None, _format_request_error(fallback_exc)

    head_sha: str | None = None
    latest_extras: tuple[str, ...] = ()
    latest_actor = ""
    for page in range(1, 51):
        raw, err = _fetch(f"issues/{pr_number}/comments?per_page=100&page={page}")
        if err is not None or raw is None:
            return (), "", err
        if head_sha is None and "ci-merge-extras:" in raw:
            pr_raw, err = _fetch(f"pulls/{pr_number}")
            if err is not None or pr_raw is None:
                return (), "", err
            try:
                pr_obj = json.loads(pr_raw)
            except ValueError as exc:
                return (), "", (" ".join(str(exc).split()) or "invalid JSON")
            head = pr_obj.get("head") if isinstance(pr_obj, dict) else None
            sha = head.get("sha") if isinstance(head, dict) else None
            if not isinstance(sha, str) or not sha:
                return (), "", "missing PR head SHA"
            head_sha = sha
        try:
            items = json.loads(raw)
            found, p_extras, p_actor = parse_merge_queue_comments_page(
                items, head_sha=head_sha or ""
            )
        except ValueError as exc:
            return (), "", (" ".join(str(exc).split()) or "invalid JSON")
        if found:
            latest_extras, latest_actor = p_extras, p_actor
        if len(items) < 100:
            break
    else:
        return (), "", "comment history exceeds 5000 comments"
    return latest_extras, latest_actor, None


# The `tests` plugin (`tests#v1.0.0` in a step file) as `pipeline upload
# --dry-run --format json` names it: by its full source, before the `#`.
_TESTS_PLUGIN_SOURCE = "github.com/buildkite-plugins/tests-buildkite-plugin"


def _add_fail_fast(steps: Sequence[Any]) -> None:
    """Make a parsed pipeline's steps stop once the build fails.

    `steps` is the `steps` of `pipeline upload --dry-run --format json`, edited
    in place. Every command step gets `cancel_on_build_failing`, and the pytest
    command of each `tests` plugin gets `-x`, so a shard stops at its first
    failing test.
    """
    for step in tpu_generations.own_steps(steps):
        # The agent treats a step with any of these keys as a command step.
        if not {"command", "commands", "plugins"} & step.keys():
            continue
        # This step runs after a failure on purpose, so it is left to run.
        if step.get("allow_dependency_failure"):
            continue
        step["cancel_on_build_failing"] = True
        for plugin in step.get("plugins") or []:
            for name, config in plugin.items() if isinstance(plugin, dict) else ():
                if name.partition("#")[0] != _TESTS_PLUGIN_SOURCE:
                    continue
                cmd = config.get("test-cmd", "") if isinstance(config, dict) else ""
                if cmd.startswith("pytest "):
                    config["test-cmd"] = "pytest -x " + cmd.removeprefix("pytest ")


def _disable_test_engine_uploads(steps: Sequence[Any]) -> int:
    """Set `upload-results: false` on every `tests` plugin step in place.

    `tests#v1.0.0` defaults `BUILDKITE_PLUGIN_TESTS_UPLOAD_RESULTS` to `true`
    and exports `BUILDKITE_TEST_ENGINE_UPLOAD_RESULTS` from it, overwriting
    any plain step env var. Setting `upload-results: false` in the plugin
    config keeps `bktec` test splitting active while stopping result uploads
    to Test Engine (`tpu-ci`).
    """
    count = 0
    for step in tpu_generations.own_steps(steps):
        for plugin in step.get("plugins") or []:
            for name, config in plugin.items() if isinstance(plugin, dict) else ():
                if name.partition("#")[0] != _TESTS_PLUGIN_SOURCE:
                    continue
                if isinstance(config, dict):
                    config["upload-results"] = False
                    count += 1
    return count


def _add_record_env(steps: Sequence[Any]) -> int:
    """Set CI_DIFF_AWARE_RECORD=1 on a parsed pipeline's command steps.

    `steps` is the `steps` of `pipeline upload --dry-run --format json`, edited
    in place. Step env, not the pipeline's: it reaches only these steps, and
    kubernetes/run.sh and run_multihost.sh forward it into the pods. Returns
    how many steps.
    """
    count = 0
    for step in tpu_generations.own_steps(steps):
        # The agent treats a step with any of these keys as a command step.
        if not {"command", "commands", "plugins"} & step.keys():
            continue
        env = step.setdefault("env", {})
        if not isinstance(env, dict):
            raise ValueError(f"step {step.get('key')!r} has a non-mapping env")
        env[_DIFF_AWARE_RECORD_ENV] = "1"
        count += 1
    return count


# One `if` term that compares two string literals, such as '"1" != "1"' once
# prepare_upload_yaml has substituted build.env("NIGHTLY"). A `$` means a
# variable the upload has not interpolated, so that term is not a literal.
_LITERAL_COMPARISON_RE = re.compile(r'"([^"$]*)"\s*(==|!=)\s*"([^"$]*)"')


def _if_is_false(condition: Any) -> bool:
    """Whether a step's `if` is plainly false: `&&`-joined terms, one of
    them a comparison of two string literals that does not hold. Any other
    condition may be true, so it is not."""
    if not isinstance(condition, str) or "||" in condition or "(" in condition:
        return False
    for term in condition.split("&&"):
        match = _LITERAL_COMPARISON_RE.fullmatch(term.strip())
        if match and (match[1] == match[3]) != (match[2] == "=="):
            return True
    return False


def _recorded_keys(steps: Sequence[Any]) -> list[str]:
    """The keys of a parsed pipeline's steps that record (_add_record_env)
    and will run: a step (or group) whose `if` is plainly false, such as a
    `*_pr` step in a Nightly, is left out, so the map step never waits on a
    step Buildkite drops."""
    keys = []
    for step in steps:
        if not isinstance(step, dict) or _if_is_false(step.get("if")):
            continue
        if isinstance(step.get("steps"), list):
            keys += _recorded_keys(step["steps"])
        elif (
            isinstance(step.get("key"), str)
            and isinstance(step.get("env"), dict)
            and step["env"].get(_DIFF_AWARE_RECORD_ENV) == "1"
        ):
            keys.append(step["key"])
    return keys


def _diff_aware_skips(env: Mapping[str, str]) -> dict[str, str]:
    """Step key -> skip reason, from this build's `diff-aware` meta-data.

    `run_bootstrap` writes the record before any TPU lane goes up, and every
    later stage's uploader reads the same build's meta-data, so no value can
    come from another build or the environment. A missing or unreadable
    record skips nothing.
    """
    got = _agent(
        "meta-data", "get", _DIFF_AWARE_META, "--default", "", check=False, env=env
    )
    if got.returncode != 0:
        print(
            f"WARNING: could not read {_DIFF_AWARE_META} meta-data "
            f"(buildkite-agent exited {got.returncode}); skipping nothing",
            file=sys.stderr,
        )
        return {}
    raw = (got.stdout or "").strip()
    if not raw:
        return {}
    try:
        record = json.loads(raw)
    except ValueError:
        record = None
    skipped = record.get("skipped") if isinstance(record, dict) else None
    if not isinstance(skipped, list) or not all(isinstance(k, str) for k in skipped):
        print(
            f"WARNING: ignoring malformed {_DIFF_AWARE_META} meta-data; "
            "skipping nothing",
            file=sys.stderr,
        )
        return {}
    return {key: select_pr_tests.SKIP_REASON for key in skipped}


def _edited_copy(
    pipeline: dict[str, Any] | None, edit: Callable[[list[Any]], Any]
) -> tuple[dict[str, Any] | None, Any, str]:
    """`(copy, result, error)`: `edit` applied to a copy of `pipeline`'s steps.

    On a copy, so an edit that fails part-way leaves `pipeline` as it was. The
    copy is None when there is no pipeline to edit or `edit` raised (`error`
    then says why).
    """
    if pipeline is None:
        return None, None, ""
    candidate = json.loads(json.dumps(pipeline))
    try:
        result = edit(candidate.get("steps") or [])
    except Exception as exc:
        return None, None, str(exc)
    return candidate, result, ""


def upload_with_priority(
    yaml_file: str,
    *,
    repo_root: pathlib.Path = _REPO_ROOT,
    job_priority: int,
    nightly: bool,
    heavy_perf: bool | None = None,
    pr_tpu_concurrency_group: str | None,
    pr_tpu_jobs_per_author: int = PR_TPU_JOBS_PER_AUTHOR,
    env: Mapping[str, str],
    tpu_generation: tpu_generations.TpuGeneration | None = None,
    fail_fast: bool = False,
    diff_aware_skips: Mapping[str, str] | None = None,
    diff_aware_record: bool = False,
    upload_test_results: bool = True,
) -> list[str]:
    """Upload one pipeline YAML file with priority, diff-aware skips, and
    optional PR TPU capping.

    `tpu_generation` is the upload's TPU generation, for a file that goes up
    once per generation: the file reads its variables, and its key and label
    prefixes are stamped on the steps (tpu_generations.stamp_tpu_generation).
    That upload fails with BootstrapError rather than go up unstamped: its
    steps would take the keys and labels of every other generation's.

    `fail_fast` makes the steps stop once the build fails (_add_fail_fast).
    `diff_aware_skips` (step key -> reason) marks those steps `skip:`.
    `diff_aware_record` makes the steps record which code they run
    (_add_record_env). `upload_test_results=False` sets `upload-results: false`
    on every `tests` plugin step (_disable_test_engine_uploads).

    Returns the keys of the steps that went up recording and will run (as
    uploaded, with any TPU generation prefix; a step or group whose `if` is
    plainly false is left out, _recorded_keys), for the map step that waits on
    them (diff_aware_map_step); empty when none did.
    """
    upload = yaml_file
    if tpu_generation is not None:
        upload = f"{yaml_file} for TPU {tpu_generation.name}"
        env = {**env, **tpu_generation.upload_env()}
    print(f"--- :pipeline: Uploading {upload} with priority {job_priority}")
    raw_yaml = (repo_root / yaml_file).read_text(encoding="utf-8")
    payload = prepare_upload_yaml(
        raw_yaml, job_priority=job_priority, nightly=nightly, heavy_perf=heavy_perf
    )
    skips = {} if nightly else dict(diff_aware_skips or {})

    if (
        tpu_generation is None
        and not pr_tpu_concurrency_group
        and not fail_fast
        and not skips
        and not diff_aware_record
        and upload_test_results
    ):
        _agent("pipeline", "upload", input_text=payload, env=env)
        return []

    # The file is read once by the agent via --dry-run (anchors and
    # interpolation resolved), edited, and the result is uploaded as is.
    pipeline: dict[str, Any] | None = None
    problem = ""
    dry_run = _agent(
        "pipeline",
        "upload",
        "--dry-run",
        "--format",
        "json",
        input_text=payload,
        check=False,
        env=env,
    )
    if dry_run.returncode != 0 or dry_run.stdout is None:
        problem = f"--dry-run exited {dry_run.returncode}"
    else:
        try:
            parsed = json.loads(dry_run.stdout)
        except ValueError as exc:
            problem = f"--dry-run did not print JSON: {exc}"
        else:
            if isinstance(parsed, dict):
                pipeline = parsed
            else:
                problem = (
                    f"expected JSON object from --dry-run, got {type(parsed).__name__}"
                )

    # Steps diff-aware selection does not need are marked `skip:`, before a TPU
    # generation stamps its prefixes on the keys the skips name. If that fails
    # the file goes up without the skips rather than failing the build.
    if skips:
        marked_copy, marked, error = _edited_copy(
            pipeline, lambda steps: select_pr_tests.mark_skipped(steps, skips)
        )
        if marked_copy is not None:
            pipeline = marked_copy
            if marked:
                print(f"Diff-aware selection skipped {marked} step(s) of {upload}")
        elif tpu_generation is None or pipeline is not None:
            # A per-generation file that could not be read is not uploaded
            # at all (below), so only warn about the skips when it will be.
            print(
                f"WARNING: could not apply diff-aware skips to {upload} "
                f"({error or problem}); uploading it without them",
                file=sys.stderr,
            )

    # A Nightly of main's steps record which code they run. If that fails the
    # file goes up unrecorded rather than failing the build.
    recording = False
    if diff_aware_record:
        recorded, count, error = _edited_copy(pipeline, _add_record_env)
        if recorded is not None:
            pipeline = recorded
            recording = True
            print(f"Diff-aware recording on for {count} step(s) of {upload}")
        elif tpu_generation is None or pipeline is not None:
            print(
                f"WARNING: could not turn on diff-aware recording for {upload} "
                f"({error or problem}); uploading it unrecorded",
                file=sys.stderr,
            )

    if tpu_generation is not None:
        if pipeline is None:
            raise BootstrapError(
                f"ERROR: could not read {upload} to stamp its steps ({problem}); "
                "not uploading it unstamped"
            )
        try:
            tpu_generations.stamp_tpu_generation(
                pipeline.get("steps") or [], tpu_generation
            )
        except ValueError as exc:
            raise BootstrapError(f"ERROR: {exc}") from exc

    # Without the parsed file, the steps go up as they are and run every test.
    if fail_fast:
        if pipeline is None:
            print(
                f"WARNING: could not make {upload} fail fast: {problem}",
                file=sys.stderr,
            )
        else:
            _add_fail_fast(pipeline.get("steps") or [])

    # Best-effort, like fail_fast above: if --dry-run failed to parse, the file
    # still goes up rather than failing the build.
    if not upload_test_results:
        if pipeline is None:
            print(
                f"WARNING: could not disable Test Engine result uploads for "
                f"{upload}: {problem}",
                file=sys.stderr,
            )
        else:
            disabled = _disable_test_engine_uploads(pipeline.get("steps") or [])
            if disabled:
                print(
                    f"Disabled Test Engine result uploads on {disabled} step(s) "
                    f"of {upload}"
                )

    # A pull-request build's TPU steps go in its author's concurrency group. If
    # that fails the file goes up uncapped rather than failing the build.
    if pr_tpu_concurrency_group:
        group = pr_tpu_concurrency_group
        capped, _, error = _edited_copy(
            pipeline,
            lambda steps: cap_pr_tpu_concurrency.cap(
                steps, group, pr_tpu_jobs_per_author
            ),
        )
        if capped is None:
            if error or problem:
                print(
                    f"WARNING: failed to cap TPU concurrency for {upload}: "
                    f"{error or problem}",
                    file=sys.stderr,
                )
            print(
                f"WARNING: could not put {upload} in {pr_tpu_concurrency_group}; "
                "uploading it uncapped",
                file=sys.stderr,
            )
        else:
            pipeline = capped

    if pipeline is None:
        _agent("pipeline", "upload", input_text=payload, env=env)
        return []
    _agent(
        "pipeline",
        "upload",
        "--no-interpolation",
        input_text=json.dumps(pipeline) + "\n",
        env=env,
    )
    return _recorded_keys(pipeline.get("steps") or []) if recording else []


def upload_generations(
    path: str, extras: Collection[str] = ()
) -> tuple[tpu_generations.TpuGeneration | None, ...]:
    """Return the TPU generation of each upload of `path`, in upload order.

    A file in TPU_GENERATION_FILES goes up once per generation the build's
    `extras` pick (tpu_generations.picked_generations): DEFAULT_TPU_GENERATIONS
    without a TPU generation extra. Any other file goes up once, for no
    generation (None), whatever `extras` are.
    """
    if path not in tpu_generations.TPU_GENERATION_FILES:
        return (None,)
    return tpu_generations.picked_generations(
        tpu_generations.TPU_GENERATION_FILES[path], extras
    )


def upload_stages(
    stages: Sequence[Sequence[str]],
    env: Mapping[str, str] | None = None,
    *,
    repo_root: pathlib.Path = _REPO_ROOT,
    stage_index: int = 0,
    fail_fast: bool = False,
    record_lanes: Collection[str] = (),
) -> int:
    """Upload `stages[0]`'s lane files and, if more stages remain, `wait` + uploader.

    The `wait` step gates `rest` on every step uploaded in `stages[0]` (including
    Docker image builds in `pipeline_build.yml`, all
    `pipeline_cpu.yml` checks and the test wheels of `pipeline_build_wheels.yml`);
    a retried uploader skips lanes it already uploaded.
    A file in TPU_GENERATION_FILES goes up once per generation the build's
    CI_EXTRAS picks (see upload_generations). With `fail_fast` every stage's
    steps stop once the build fails (_add_fail_fast). The steps of
    `record_lanes` record which code they run (_add_record_env); only this
    call's stage, as no later stage's uploader is passed them, which is enough
    for the single-stage suites of a Nightly of main. Once they are up, the
    map step that waits on the steps that record goes up too
    (_upload_diff_aware_map).
    """
    for stage in stages:
        for lane in stage:
            lane_file = f".buildkite/pipeline_{lane}.yml"
            if not (repo_root / lane_file).is_file():
                raise BootstrapError(f"ERROR: lane file '{lane_file}' not found")

    child_env = dict(os.environ if env is None else env)
    step_key = child_env.get("BUILDKITE_STEP_KEY", "")
    if step_key.startswith("upload_stage_"):
        stage_index = int(step_key.removeprefix("upload_stage_"))
    stage_key = f"upload_stage_{stage_index}"
    job_priority = int(_env_or(child_env, "JOB_PRIORITY", str(PRIORITIES["other"][0])))
    nightly = _env_or(child_env, "NIGHTLY", "0") == "1"
    # run_bootstrap passes its decision to a later stage's uploader in the
    # step env; without it (an uploader run by hand), follow NIGHTLY.
    heavy_perf = _env_or(child_env, "HEAVY_PERF", "1" if nightly else "0") == "1"
    # run_bootstrap passes its Test Engine upload allowlist decision in the
    # step env; default to disabled (fail closed) for hand-run uploaders.
    upload_test_results = _env_or(child_env, TEST_ENGINE_UPLOAD_RESULTS_ENV, "0") == "1"
    concurrency_group = child_env.get("PR_TPU_CONCURRENCY_GROUP") or None
    # The build's extras as run_bootstrap resolved them, passed on to a later
    # stage's uploader in its step env below. Checked again here, before
    # anything goes up, for an uploader run by hand.
    extras = _parse_ci_extras(child_env.get("CI_EXTRAS", ""))
    # Read once for the whole stage, from this build's meta-data.
    diff_aware_skips = {} if nightly else _diff_aware_skips(child_env)

    # Buildkite inserts each `pipeline upload` right after the currently running
    # step (LIFO), so upload `wait` + the next-stage uploader first and then
    # `stages[0]` in reverse order so `stages[0]` runs before the `wait`.
    stage_num = stage_index + 1
    rest = stages[1:]
    print(f"Stage {stage_num} now: {', '.join(stages[0])}")
    for offset, next_stage in enumerate(rest, start=1):
        prev_num = stage_num + offset - 1
        print(
            f"Stage {prev_num + 1} after stage {prev_num} passes: "
            f"{', '.join(next_stage)}"
        )
    if len(stages[0]) > 1 or rest:
        print(
            "Uploading in reverse order (Buildkite inserts each upload right "
            "after the running step)."
        )
    if rest:
        next_key = f"upload_stage_{stage_index + 1}"
        print(
            f"--- :pipeline: Stage {stage_num + 1} is uploaded by step "
            f"{next_key} after a wait"
        )
        step_env = {
            k: child_env[k]
            for k in (
                "CI_EXTRAS",
                EXPERIMENTAL_MODELS_ENV,
                "JOB_PRIORITY",
                "NIGHTLY",
                "HEAVY_PERF",
                "PR_TPU_CONCURRENCY_GROUP",
                TEST_ENGINE_UPLOAD_RESULTS_ENV,
            )
            if child_env.get(k)
        }
        stage_args = " ".join(",".join(s) for s in rest)
        if fail_fast:
            stage_args = f"--fail-fast {stage_args}"
        uploader = {
            "priority": job_priority,
            "steps": [
                "wait",
                {
                    "label": f":pipeline: Upload {', '.join(rest[0])}",
                    "key": next_key,
                    "agents": {"queue": "cpu"},
                    "timeout_in_minutes": 15,
                    "retry": {
                        "manual": {"permit_on_passed": False},
                        "automatic": [{"exit_status": -1, "limit": 2}],
                    },
                    "env": step_env,
                    "command": (
                        "python3 .buildkite/scripts/bootstrap.py "
                        f"upload-stages {stage_args}"
                    ),
                },
            ],
        }
        _agent(
            "pipeline",
            "upload",
            input_text=json.dumps(uploader) + "\n",
            env=child_env,
        )

    recorded_keys: list[str] = []
    # Every recording upload whose steps are known, this run or an earlier one.
    recorded_known = True
    for lane in reversed(stages[0]):
        lane_file = f".buildkite/pipeline_{lane}.yml"
        # A file in TPU_GENERATION_FILES goes up once per generation, each with
        # its own record, so a retried uploader sends up only the ones it has
        # not: Buildkite rejects a step key uploaded twice.
        for generation in upload_generations(lane_file, extras):
            upload = f"{lane}:{generation.name}" if generation else lane
            meta_key = f"upload-stages:{stage_key}:{upload}"
            # The keys of this upload's steps that record, kept so a retried
            # uploader that skips the upload still knows what the map waits on.
            recorded_meta = f"upload-stages:{stage_key}:recorded:{upload}"
            if (
                _agent(
                    "meta-data", "exists", meta_key, check=False, env=child_env
                ).returncode
                == 0
            ):
                print(f"Skipping {upload} (already uploaded for {stage_key})")
                if lane in record_lanes:
                    restored = _restored_keys(recorded_meta, child_env)
                    if restored is None:
                        recorded_known = False
                    else:
                        recorded_keys += restored
                continue
            keys = upload_with_priority(
                lane_file,
                repo_root=repo_root,
                job_priority=job_priority,
                nightly=nightly,
                heavy_perf=heavy_perf,
                pr_tpu_concurrency_group=concurrency_group,
                env=child_env,
                tpu_generation=generation,
                fail_fast=fail_fast,
                diff_aware_skips=diff_aware_skips,
                diff_aware_record=lane in record_lanes,
                upload_test_results=upload_test_results,
            )
            if lane in record_lanes:
                # Before meta_key, so an upload marked done always has its keys.
                try:
                    _agent(
                        "meta-data",
                        "set",
                        recorded_meta,
                        json.dumps(keys),
                        env=child_env,
                    )
                except (OSError, subprocess.CalledProcessError) as exc:
                    # This attempt still knows the keys; only a retry that
                    # skips the upload cannot read them, and adds no map step.
                    print(
                        f"WARNING: could not record {upload}'s recording steps in "
                        f"meta-data {recorded_meta} ({exc})",
                        file=sys.stderr,
                    )
            recorded_keys += keys
            _agent("meta-data", "set", meta_key, "1", env=child_env)
    # Only a build with NIGHTLY=1 gets the map step: there every
    # build.env("NIGHTLY") in an `if` is substituted (prepare_upload_yaml), so
    # _recorded_keys can leave out each step Buildkite will drop.
    if (recorded_keys or not recorded_known) and nightly:
        _upload_diff_aware_map(
            recorded_keys,
            complete=recorded_known,
            stage_key=stage_key,
            job_priority=job_priority,
            env=child_env,
        )
    return 0


def _restored_keys(meta_key: str, env: Mapping[str, str]) -> list[str] | None:
    """The step keys an earlier attempt of this uploader stored in `meta_key`
    (upload_stages), or None if they cannot be read."""
    got = _agent("meta-data", "get", meta_key, check=False, env=env)
    if got.returncode != 0:
        return None
    try:
        keys = json.loads((got.stdout or "").strip())
    except ValueError:
        return None
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        return None
    return keys


def _upload_diff_aware_map(
    recorded_keys: Collection[str],
    *,
    complete: bool = True,
    stage_key: str,
    job_priority: int,
    env: Mapping[str, str],
) -> None:
    """Upload the map step (diff_aware_map_step) after the steps that record.

    Once per stage, like the lanes, so a retried uploader does not send it up
    twice. A retry that skipped lanes it had already uploaded still waits on
    their steps: upload_stages reads their keys back from meta-data, and
    passes `complete=False` when it could not, so no map step goes up rather
    than one that misses steps. A failed upload only warns: the tests are
    already up.
    """
    meta_key = f"upload-stages:{stage_key}:{_DIFF_AWARE_MAP_STEP_KEY}"
    if _agent("meta-data", "exists", meta_key, check=False, env=env).returncode == 0:
        print("Skipping the diff-aware map step (already uploaded)")
        return
    if not complete:
        print(
            "WARNING: could not read which steps an earlier attempt of this "
            "uploader set to record; not uploading the diff-aware map step, so "
            "this build publishes no map",
            file=sys.stderr,
        )
        return
    step = diff_aware_map_step(recorded_keys)
    print(
        f"--- :pipeline: Uploading the diff-aware map step after "
        f"{len(step['depends_on'])} recorded step(s)"
    )
    try:
        _agent(
            "pipeline",
            "upload",
            input_text=json.dumps({"priority": job_priority, "steps": [step]}) + "\n",
            env=env,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(
            f"WARNING: could not upload the diff-aware map step ({exc}); "
            "unless an earlier attempt of this uploader sent it up, this build "
            "publishes no map",
            file=sys.stderr,
        )
        return
    try:
        _agent("meta-data", "set", meta_key, "1", env=env)
    except (OSError, subprocess.CalledProcessError) as exc:
        # The step is up; only the record of that is missing. A retried
        # uploader would send it up again, which Buildkite refuses (the key is
        # taken), and that only warns above.
        print(
            f"WARNING: uploaded the diff-aware map step but could not record "
            f"that in meta-data {meta_key} ({exc})",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def _may_select(ctx: BuildContext) -> bool:
    """Whether diff-aware selection may run on this build at all.

    A PR build or a `/ci run` build (`is_pr` already excludes the merge
    queue), and not one that runs the nightly suite or tests another vLLM
    commit or a canary wheel.
    """
    return (
        (ctx.is_pr or ctx.ci_run_tpu)
        and not ctx.nightly_env
        and not ctx.vllm_commit_override
        and not ctx.is_torchtpu_canary
    )


def _diff_aware_selection(
    ctx: BuildContext,
    suite: Suite,
    changed_files: Sequence[str],
    *,
    env: Mapping[str, str],
    repo_root: pathlib.Path,
) -> select_pr_tests.Selection | None:
    """Run diff-aware test selection for a plain PR build.

    Records the result (meta-data `diff-aware`, plus an annotation when
    anything would be skipped) and returns it; returns None when the build is
    not eligible, the mode is off, or selection fails (every step then runs).
    A PR build and a `/ci run` build of the plain PR suite select. Merge-queue
    builds never do (the queue is the merge gate), and neither does a build
    that tests another vLLM commit or a canary wheel. A `/ci run` build gets no
    changed files from `_changed_files` (so it never takes the docs-only
    skip); `run_bootstrap` reads its PR's changes and passes them in.
    """
    if suite is not _PR_SUITES["pr"] or not _may_select(ctx):
        return None
    raw_mode = env.get("CI_DIFF_AWARE_MODE", "")
    mode = select_pr_tests.parse_mode(raw_mode)
    if raw_mode.strip() and raw_mode.strip().lower() != mode:
        print(
            f"WARNING: CI_DIFF_AWARE_MODE={raw_mode!r} is not a mode "
            f"({', '.join(select_pr_tests.MODES)}); using {mode}",
            file=sys.stderr,
        )
    if mode == "off":
        return None
    split = mode == "split"
    if not changed_files:
        return None
    print("--- :mag: Diff-aware test selection")
    try:
        if split:
            mode = select_pr_tests.split_half(ctx.pull_request)
            print(
                f"Diff-aware 50/50 split: PR {ctx.pull_request or '(none)'} is "
                f"in the {mode} half"
            )
        config = select_pr_tests.load_config(repo_root)
        selection = select_pr_tests.select(
            changed_files, config, mode=mode, repo_root=repo_root, split=split
        )
    except Exception as exc:  # never fail or narrow a build on a selector bug
        note = f"Diff-aware test selection failed; running every step: {exc}"
        print(f"WARNING: {note}", file=sys.stderr)
        _agent(
            "annotate",
            "--style",
            "warning",
            "--context",
            _DIFF_AWARE_META,
            note,
            env=env,
        )
        return None
    print(selection.summary())
    _agent(
        "meta-data",
        "set",
        _DIFF_AWARE_META,
        json.dumps(selection.record(), sort_keys=True),
        env=env,
    )
    if selection.would_skip:
        _agent(
            "annotate",
            "--style",
            "info",
            "--context",
            _DIFF_AWARE_META,
            selection.summary(),
            env=env,
        )
    return selection


def run_bootstrap(
    env: Mapping[str, str] | None = None,
    *,
    repo_root: pathlib.Path = _REPO_ROOT,
) -> int:
    """Execute the full Buildkite bootstrap flow and return an exit status."""
    child_env = dict(os.environ if env is None else env)
    ctx = BuildContext.from_env(child_env)
    # A post-merge build honors the merged PR's skip-tpu-ci label until cutover.
    if (
        ctx.is_post_merge
        and not ctx.ci_pr_push_cpu_only
        and (pr := parse_merged_pr_number(ctx.message))
    ):
        ctx = replace(ctx, labels=_github_labels(pr, env=child_env))
    try:
        ctx.check_suite_labels()
    except BootstrapError as exc:
        _agent(
            "annotate",
            "--style",
            "error",
            "--context",
            "ci-labels",
            str(exc),
            env=child_env,
        )
        raise

    # 1. Kind and priority (metadata).
    print("--- Determining job priority")
    kind = build_kind(ctx)
    job_priority, workload_priority = PRIORITIES[kind]
    print(f"Build type: {kind} - Priority: {job_priority}")
    child_env["JOB_PRIORITY"] = str(job_priority)
    _agent("meta-data", "set", "JOB_PRIORITY", str(job_priority), env=child_env)
    # The kube launcher submits every workload of the build at this Kueue
    # priority class (ci-infra launch.py). None leaves them unclassed, at 0.
    if workload_priority is not None:
        _agent(
            "meta-data", "set", "WORKLOAD_PRIORITY", workload_priority, env=child_env
        )
    if kind == "oncall-fix":
        _agent(
            "annotate",
            "--style",
            "warning",
            "--context",
            "oncall-fix",
            "Runs at on-call priority (`oncall-fix` label): "
            "ahead of every other build, including main.",
            env=child_env,
        )

    # 2. Skip checks ([skip ci], docs-only).
    print("--- :git: Checking if CI build should be skipped")
    if (
        not ctx.is_merge_queue
        and not ctx.is_ci_command
        and not ctx.tests_whole_tree
        and has_skip_ci_marker(ctx.message)
    ):
        print("Commit message contains [skip ci]. Skipping build.")
        return 0
    changed_files = _changed_files(ctx, env=child_env)
    if changed_files:
        print("Files changed:")
        print("\n".join(changed_files))
        if only_docs_changed(changed_files):
            if ctx.is_merge_queue:
                _agent(
                    "annotate",
                    "--style",
                    "info",
                    "--context",
                    "docs-only",
                    "Docs-only change; skipped CPU and TPU checks in the merge queue.",
                    env=child_env,
                )
            if ctx.runs_precommit:
                print("Only documentation/non-code files changed. Running pre-commit.")
                upload_stages((("precommit",),), child_env, repo_root=repo_root)
                return 0
            print("Only documentation/non-code files changed. Skipping CI build.")
            return 0
        print("Code files changed. Proceeding with pipeline upload.")

    # 3. vLLM commit and canary leg.
    print("--- Starting Buildkite Bootstrap")
    if ctx.is_vllm_canary:
        tokens = _git(
            "ls-remote",
            "https://github.com/vllm-project/vllm.git",
            "HEAD",
            check=True,
            env=child_env,
        ).stdout.split()
        base_vllm_hash = tokens[0] if tokens else ""
    else:
        base_vllm_hash = read_pinned_vllm_commit(repo_root)
    vllm_commit_hash = ctx.vllm_commit_override or base_vllm_hash
    _agent("meta-data", "set", "VLLM_COMMIT_HASH", vllm_commit_hash, env=child_env)
    print(f"Using vLLM commit: {vllm_commit_hash}")
    if ctx.canary_leg is not None:
        _agent(
            "meta-data", "set", "TORCHTPU_NIGHTLY_LEG", ctx.canary_leg, env=child_env
        )
        print(f"Using canary leg: {ctx.canary_leg}")
    marker_prefix = resolve_image_marker_prefix(ctx)
    if marker_prefix is not None:
        _agent(
            "meta-data",
            "set",
            "CI_IMAGE_MARKER_PREFIX",
            marker_prefix,
            env=child_env,
        )
        print(f"Using CI image marker prefix: {marker_prefix}")

    # 4. Suite selection, NIGHTLY policy, and annotation.
    if (
        not ctx.ci_precheck
        and ctx.is_merge_queue
        and not _RELEASE_BRANCH_RE.match(ctx.merge_queue_base_branch)
        and ctx.merge_queue_pr_number
    ):
        mq_extras: tuple[str, ...] = ()
        mq_actor = ""
        mq_err: str | None = None
        for attempt in range(1, _MQ_EXTRAS_ATTEMPTS + 1):
            mq_extras, mq_actor, mq_err = _merge_queue_pr_extras(
                ctx.merge_queue_pr_number, env=child_env
            )
            if mq_err is None:
                break
            print(f"Could not read /ci merge extras (attempt {attempt}): {mq_err}")
            if attempt < _MQ_EXTRAS_ATTEMPTS:
                time.sleep(_MQ_EXTRAS_RETRY_SECONDS * attempt)
        if mq_err is not None:
            msg = (
                f"ERROR: could not read /ci merge extras for PR "
                f"#{ctx.merge_queue_pr_number}: {mq_err}. Add the PR to the merge "
                "queue again to retry."
            )
            _agent(
                "annotate",
                "--style",
                "error",
                "--context",
                "ci-merge-extras",
                msg,
                env=child_env,
            )
            raise BootstrapError(msg)
        if mq_extras:
            print(
                f"Merge-queue extras for PR #{ctx.merge_queue_pr_number}: "
                f"{', '.join(mq_extras)} (by @{mq_actor})"
            )
        ctx = replace(ctx, mq_extras=mq_extras)

    suite = choose_suite(ctx)
    nightly = ctx.nightly_env or suite.nightly
    # The suite decides the heavy perf steps, else they follow NIGHTLY. There
    # is no build-level input: CI_SUITE=performance is the way to ask for heavy
    # perf without NIGHTLY=1.
    heavy_perf = nightly if suite.heavy_perf is None else suite.heavy_perf
    # A build tied to a PR (a push, `/ci run`, `/ci precheck` or a merge-queue
    # build) fails fast: its first failure already answers whether the change
    # is OK. Other builds report every failure:
    # - a build not tied to a PR (post-merge, scheduled, release, canary);
    # - a nightly-suite build, PR-tied or not: it is asked for to see every
    #   nightly failure, `main`'s nightly often fails on its own, and the
    #   nightly model and feature steps (upload_models_and_features.sh) are
    #   uploaded at run time without fail-fast anyway;
    # - a build that names a TPU generation extra: v6e steps do not pass yet and
    #   are not soft_fail, so failing fast would cancel the v7x steps too.
    fail_fast = (
        (ctx.is_pr or ctx.is_ci_command or ctx.is_merge_queue)
        and not nightly
        and not ctx.extras & set(tpu_generations.TPU_GENERATION_EXTRAS)
    )
    # A merge-queue or `/ci run` build starts its TPU lanes with the CPU checks
    # (all of the suite's lanes in one stage, as a post-merge build does) rather
    # than waiting for the CPU checks to pass: someone asked for these TPU
    # results, a push already ran the CPU checks, the queue's check timeout (360
    # min at most) covers the whole build, and a fail-fast build still ends at
    # the first CPU failure. Only a PR push that runs TPU waits for the CPU
    # checks: pushes are frequent and often broken.
    start_tpu_with_cpu = len(suite.stages) > 1 and (
        ctx.is_merge_queue or ctx.ci_run_tpu
    )
    nightly_tag = " [NIGHTLY=1]" if nightly else ""
    if heavy_perf != nightly:
        nightly_tag += " [heavy perf]" if heavy_perf else " [no heavy perf]"
    about = suite.about
    if start_tpu_with_cpu:
        build = "merge queue" if ctx.is_merge_queue else "/ci run"
        about = f"{build}: the CPU checks, test wheels and TPU lanes start together"
        if fail_fast:
            about += "; the build stops at the first failure"
        else:
            about += "; every step runs to the end"
    suite_note = f"CI suite: {suite.name}{nightly_tag}: {about}"
    print(f"--- :pipeline: Suite {suite.name}{nightly_tag} (priority {job_priority})")
    print(suite_note)
    _agent(
        "annotate",
        "--style",
        "info",
        "--context",
        "ci-suite",
        suite_note,
        env=child_env,
    )
    try:
        tpu_note = tpu_generations_note(ctx, suite)
    except BootstrapError as exc:
        _agent(
            "annotate",
            "--style",
            "error",
            "--context",
            "ci-tpu-generations",
            str(exc),
            env=child_env,
        )
        raise
    if tpu_note is not None:
        print(tpu_note)
        _agent(
            "annotate",
            "--style",
            "info",
            "--context",
            "ci-tpu-generations",
            tpu_note,
            env=child_env,
        )

    # 5. Diff-aware test selection (its record, read by every stage's upload,
    # is the build's `diff-aware` meta-data), then env exports (NIGHTLY,
    # HEAVY_PERF, RUN_WHEEL_SMOKE_TEST, CI_EXTRAS, PR_TPU_CONCURRENCY_GROUP).
    # A /ci build's PR changes are read once, here: for selection and for the
    # experimental model-folder steps (not for the docs-only skip above).
    if ctx.is_ci_command and not nightly:
        changed_files = _pr_changed_files(ctx, env=child_env)
    _diff_aware_selection(ctx, suite, changed_files, env=child_env, repo_root=repo_root)
    if nightly:
        child_env["NIGHTLY"] = "1"
    # Set on every path, so a value set on the build never reaches the steps.
    # Unknown changes (empty) run them; the README has the full rules.
    run_experimental = (
        nightly or not changed_files or touches_experimental_models(changed_files)
    )
    child_env[EXPERIMENTAL_MODELS_ENV] = "1" if run_experimental else "0"
    if not run_experimental:
        print(
            "No experimental model-folder changes; the experimental "
            "model-folder steps are not uploaded."
        )
    child_env["HEAVY_PERF"] = "1" if heavy_perf else "0"
    upload_test_results = should_upload_test_results(ctx)
    child_env[TEST_ENGINE_UPLOAD_RESULTS_ENV] = "1" if upload_test_results else "0"
    if not upload_test_results:
        print(
            "Test Engine result uploads disabled for this build "
            "(bktec shard splitting remains enabled)."
        )
    # Read by the `if` of pipeline_build_wheels.yml's smoke test.
    child_env["RUN_WHEEL_SMOKE_TEST"] = (
        "1" if runs_wheel_smoke_test(ctx, suite) else "0"
    )
    # upload_stages, here and in a later stage's uploader, reads the generations
    # from CI_EXTRAS, so it gets the extras resolved above: a merge-queue
    # build's come from its /ci merge marker, never from CI_EXTRAS.
    child_env["CI_EXTRAS"] = ",".join(sorted(ctx.extras & _VALID_CI_EXTRAS))
    # Key the concurrency group on the commit author's email: every webhook
    # build carries it, whereas BUILDKITE_BUILD_CREATOR_EMAIL is missing when
    # the GitHub account is not linked to a Buildkite user.
    if (ctx.is_pr or ctx.is_ci_command) and ctx.author_email:
        concurrency_group: str | None = f"tpu-pr/{ctx.author_email.lower()}"
    else:
        concurrency_group = (
            None if ctx.is_merge_queue else ctx.pr_tpu_concurrency_group_env or None
        )
    if concurrency_group is not None:
        child_env["PR_TPU_CONCURRENCY_GROUP"] = concurrency_group

    # 6. Upload stage 0 (multi-stage suites chain later stages via upload-stages).
    stages = suite.stages
    if start_tpu_with_cpu:
        stages = (tuple(lane for stage in stages for lane in stage),)
    if ctx.runs_precommit:
        stages = (("precommit", *stages[0]), *stages[1:])
    # A Nightly of main records which code its tests and integration steps run.
    record_lanes = (
        DIFF_AWARE_RECORD_LANES & set(stages[0])
        if records_diff_aware(ctx)
        else frozenset()
    )
    if record_lanes:
        print(f"Diff-aware recording on for lanes: {', '.join(sorted(record_lanes))}")
    upload_stages(
        stages,
        child_env,
        repo_root=repo_root,
        fail_fast=fail_fast,
        record_lanes=record_lanes,
    )
    print("--- Buildkite Bootstrap Finished")
    return 0


def run_bootstrap_dev(
    env: Mapping[str, str] | None = None,
    *,
    repo_root: pathlib.Path = _REPO_ROOT,
) -> int:
    """Execute the `vllm-torchtpu-dev` bootstrap flow (`bootstrap_dev.sh`)."""
    child_env = dict(os.environ if env is None else env)
    profile = _PIPELINE_PROFILES.get(child_env.get("BUILDKITE_PIPELINE_SLUG", ""))
    canary_leg = resolve_canary_leg(
        child_env, profile_leg=profile.canary_leg if profile else None
    )
    vllm_commit_hash = read_pinned_vllm_commit(repo_root)
    _agent("meta-data", "set", "VLLM_COMMIT_HASH", vllm_commit_hash, env=child_env)
    print(f"Using vLLM commit: {vllm_commit_hash}")
    if canary_leg is not None:
        _agent("meta-data", "set", "TORCHTPU_NIGHTLY_LEG", canary_leg, env=child_env)
        print(f"Using canary leg: {canary_leg}")

    # Dev builds are experiments — they must never outrank real CI on a shared
    # queue. Default to PRIORITIES["other"][0] (2), above only the unclassed
    # nightlies; override per build with DEV_JOB_PRIORITY.
    raw_priority = _env_or(child_env, "DEV_JOB_PRIORITY", str(PRIORITIES["other"][0]))
    child_env["JOB_PRIORITY"] = raw_priority
    _agent("meta-data", "set", "JOB_PRIORITY", raw_priority, env=child_env)
    print(f"--- Dev build priority: {raw_priority}")

    pipeline_file = _env_or(
        child_env, "DEV_PIPELINE_FILE", ".buildkite/pipeline_dev.yml"
    )
    if not (repo_root / pipeline_file).is_file():
        branch = _env_or(child_env, "BUILDKITE_BRANCH", "unknown")
        commit = _env_or(child_env, "BUILDKITE_COMMIT", "unknown")
        print(
            f"ERROR: dev pipeline file '{pipeline_file}' not found on "
            f"branch '{branch}' at commit {commit}. "
            "Create it on your branch, or point DEV_PIPELINE_FILE at an existing "
            "file."
        )
        return 1

    try:
        job_priority = int(raw_priority)
    except ValueError as exc:
        raise BootstrapError(
            f"ERROR: invalid DEV_JOB_PRIORITY '{raw_priority}'; expected an integer."
        ) from exc

    upload_with_priority(
        pipeline_file,
        repo_root=repo_root,
        job_priority=job_priority,
        nightly=_env_or(child_env, "NIGHTLY", "0") == "1",
        pr_tpu_concurrency_group=child_env.get("PR_TPU_CONCURRENCY_GROUP") or None,
        env=child_env,
        upload_test_results=False,
    )
    print("--- Buildkite Dev Bootstrap Finished")
    return 0


_USAGE = (
    "Usage: bootstrap.py [dev | vllm-pin | verified-key-prefix | "
    "tpu-shapes <generation> | upload-stages [--fail-fast] <stage> [<stage> ...]]"
)


def main(argv: Sequence[str] | None = None) -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(line_buffering=True)

    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args:
            rc = run_bootstrap()
        elif args == ["dev"]:
            rc = run_bootstrap_dev()
        elif args == ["vllm-pin"]:
            print(read_pinned_vllm_commit(_REPO_ROOT))
            rc = 0
        elif args == ["verified-key-prefix"]:
            print(tpu_generations.VERIFIED_TPU_GENERATION.key_prefix)
            rc = 0
        elif args[:1] == ["tpu-shapes"] and len(args) == 2:
            by_name = tpu_generations.TPU_GENERATIONS_BY_NAME
            gen = by_name.get(args[1])
            if gen is None:
                raise BootstrapError(
                    f"ERROR: unknown TPU generation '{args[1]}'; "
                    f"known: {' '.join(sorted(by_name))}"
                )
            print(gen.shape_single, gen.shape_multi)
            rc = 0
        elif args[:1] == ["upload-stages"]:
            stage_args = args[1:]
            fail_fast = stage_args[:1] == ["--fail-fast"]
            if fail_fast:
                stage_args = stage_args[1:]
            stages = tuple(_split_labels(arg) for arg in stage_args)
            if (
                not stages
                or not all(stages)
                or any(a.startswith("-") for a in stage_args)
            ):
                raise BootstrapError(_USAGE)
            rc = upload_stages(stages, stage_index=1, fail_fast=fail_fast)
        else:
            raise BootstrapError(_USAGE)
    except BootstrapError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
