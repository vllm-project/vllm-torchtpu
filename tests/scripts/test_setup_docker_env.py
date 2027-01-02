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
"""Unit tests for `.buildkite/scripts/setup_docker_env.sh`."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Mapping

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from command_stubs import docker_calls as _docker_calls  # noqa: E402
from command_stubs import meta_sets as _meta_sets  # noqa: E402
from command_stubs import read_calls  # noqa: E402
from command_stubs import write_stub as _write_stub  # noqa: E402

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_COPIED_FILES = (
    ".buildkite/scripts/setup_docker_env.sh",
    ".buildkite/scripts/cleanup_docker.sh",
    ".buildkite/scripts/bootstrap.py",
    ".buildkite/scripts/cap_pr_tpu_concurrency.py",
    ".buildkite/scripts/select_pr_tests.py",
    ".buildkite/scripts/tpu_generations.py",
    ".buildkite/release/lib.sh",
    "docker/build_image.sh",
    "pyproject.toml",
)
_IMAGE_REPO = (
    "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/"
    "vllm-torchtpu-ci/vllm-torchtpu"
)
_FULL_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_REVISION_LABEL = "org.opencontainers.image.revision"

_AGENT_BODY = """
if args[:3] == ["meta-data", "get", "VLLM_COMMIT_HASH"]:
    print({vllm_commit!r})
elif args[:3] == ["meta-data", "get", "TORCHTPU_NIGHTLY_LEG"]:
    meta_leg = {meta_leg!r}
    if meta_leg:
        print(meta_leg)
elif args[:3] == ["meta-data", "get", "CI_IMAGE_MARKER_PREFIX"]:
    meta_marker_prefix = {meta_marker_prefix!r}
    if meta_marker_prefix:
        print(meta_marker_prefix)
"""

_DOCKER_BODY = """
# Simulate cleanup_docker.sh / manifest inspect / pull / build / push / buildx / rmi.
if args[:1] == ["manifest"]:
    sys.exit({manifest_rc})
if args[:1] == ["pull"]:
    sys.exit({pull_rc})
if args[:3] == ["buildx", "imagetools", "inspect"]:
    if "--format" in args:
        fmt = args[args.index("--format") + 1]
        if "json .Manifest" in fmt:
            if not {base_digest!r}:
                sys.exit(1)
            print(json.dumps({{"digest": {base_digest!r}}}))
        elif "revision" in fmt:
            print({base_revision!r})
        sys.exit(0)
    sys.exit({buildx_inspect_rc})
if args[:1] == ["buildx"]:
    sys.exit({buildx_rc})
sys.exit(0)
"""

_CURL_BODY = """
url = args[-1]
if url.endswith("/torch-tpu/"):
    print(
        '<a href="torch_tpu-0.2.0.dev20261122+abc-cp312-cp312-linux_x86_64.whl">'
        "torch_tpu-0.2.0.dev20261122+abc-cp312-cp312-linux_x86_64.whl</a>"
    )
elif url.endswith("/tpu-sync-torch/"):
    print(
        '<a href="tpu_sync_torch-0.0.1.dev20261122-cp312-cp312-linux_x86_64.whl">'
        "tpu_sync_torch-0.0.1.dev20261122-cp312-cp312-linux_x86_64.whl</a>"
    )
else:
    sys.exit(22)
"""


def _build_labels(build_args: list[str]) -> list[str]:
    return [
        build_args[i + 1]
        for i, arg in enumerate(build_args)
        if arg == "--label" and i + 1 < len(build_args)
    ]


def _expected_marker_inspect_call(marker_prefix: str, base_tag: str) -> list[str]:
    return [
        "buildx",
        "imagetools",
        "inspect",
        f"{_IMAGE_REPO}:{marker_prefix}-{base_tag}",
    ]


def _expected_marker_tag_call(marker_prefix: str, base_tag: str) -> list[str]:
    return [
        "buildx",
        "imagetools",
        "create",
        "--prefer-index=false",
        "-t",
        f"{_IMAGE_REPO}:{marker_prefix}-{base_tag}",
        f"{_IMAGE_REPO}:{base_tag}",
    ]


def _annotations(calls: list[dict[str, object]]) -> list[list[str]]:
    return [
        c["args"]
        for c in calls
        if c["cmd"] == "buildkite-agent"
        and isinstance(c["args"], list)
        and c["args"][:1] == ["annotate"]
    ]


def _git_env(home_dir: pathlib.Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home_dir),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }


def _run_git(
    cwd: pathlib.Path,
    *args: str,
    home_dir: pathlib.Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=_git_env(cwd.parent if home_dir is None else home_dir),
        capture_output=True,
        text=True,
        check=check,
    )


def _init_git_repo_with_origin_main(
    repo_dir: pathlib.Path,
    *,
    extra_main_commits: int = 0,
) -> tuple[str, str, str]:
    """Create a hermetic git repo with origin/main, an ancestor, and a side commit."""
    commit_flags = (
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "--no-verify",
    )
    _run_git(repo_dir, "init", "-q")
    _run_git(repo_dir, "symbolic-ref", "HEAD", "refs/heads/main")
    _run_git(repo_dir, *commit_flags, "-m", "ancestor")
    ancestor_sha = _run_git(repo_dir, "rev-parse", "HEAD").stdout.strip()
    for idx in range(extra_main_commits):
        _run_git(repo_dir, *commit_flags, "-m", f"main intermediate {idx + 1}")
    _run_git(repo_dir, *commit_flags, "-m", "main tip")
    main_tip_sha = _run_git(repo_dir, "rev-parse", "HEAD").stdout.strip()
    _run_git(repo_dir, "update-ref", "refs/remotes/origin/main", main_tip_sha)
    _run_git(repo_dir, "checkout", "-q", "-b", "side", ancestor_sha)
    _run_git(repo_dir, *commit_flags, "-m", "side commit")
    non_ancestor_sha = _run_git(repo_dir, "rev-parse", "HEAD").stdout.strip()
    return ancestor_sha, main_tip_sha, non_ancestor_sha


def _run_and_assert_main_ancestry_marker(
    test_case: TestSetupDockerEnv,
    *,
    setup_repo: Callable[[pathlib.Path], dict[str, str]],
    selected_commit: Mapping[str, str],
    should_publish: bool,
) -> None:
    """Run setup_docker_env.sh for a main marker and assert ancestry gating."""
    proc, calls = test_case._run(
        manifest_rc=0,
        meta_marker_prefix="main",
        setup_repo=setup_repo,
    )
    test_case.assertEqual(proc.returncode, 0, msg=proc.stderr)
    base_tag = f"{selected_commit['sha']}-vllmsha123"
    base_image = f"{_IMAGE_REPO}:{base_tag}"
    if should_publish:
        test_case.assertEqual(
            _docker_calls(calls, "buildx"),
            [
                _expected_marker_inspect_call("main", base_tag),
                _expected_marker_tag_call("main", base_tag),
            ],
        )
    else:
        test_case.assertIn("not an ancestor of origin/main", proc.stderr)
        test_case.assertEqual(_docker_calls(calls, "buildx"), [])
    test_case.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", base_image)])


def _curl_urls(calls: list[dict[str, object]]) -> list[str]:
    return [
        str(c["args"][-1])
        for c in calls
        if c["cmd"] == "curl" and isinstance(c["args"], list)
    ]


# The vLLM ref pinned in pyproject.toml, which an LKG image of this commit has.
_PINNED_VLLM = subprocess.run(
    [
        sys.executable,
        str(_REPO_ROOT / ".buildkite" / "scripts" / "bootstrap.py"),
        "vllm-pin",
    ],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()


class TestSetupDockerEnv(unittest.TestCase):
    """Verify non-canary reuse and single-leg canary overrides."""

    def _run(
        self,
        *,
        target: str = "dev",
        meta_leg: str = "",
        meta_marker_prefix: str = "",
        manifest_rc: int = 1,
        pull_rc: int = 0,
        buildx_inspect_rc: int = 1,
        buildx_rc: int = 0,
        extra_env: Mapping[str, str | None] | None = None,
        setup_repo: Callable[[pathlib.Path], dict[str, str]] | None = None,
        base_digest: str = "",
        base_revision: str = "deadbeef",
        vllm_commit: str = "vllmsha123",
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]]]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            # Run against a throwaway copy so docker/build_image.sh stages its
            # placeholder vllm/ directory without touching the real checkout.
            repo_dir = tmp_path / "repo"
            for rel in _COPIED_FILES:
                dest = repo_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(_REPO_ROOT / rel, dest)

            repo_env = setup_repo(repo_dir) if setup_repo is not None else {}

            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            _write_stub(
                bin_dir,
                "buildkite-agent",
                _AGENT_BODY.format(
                    meta_leg=meta_leg,
                    meta_marker_prefix=meta_marker_prefix,
                    vllm_commit=vllm_commit,
                ),
            )
            _write_stub(
                bin_dir,
                "docker",
                _DOCKER_BODY.format(
                    manifest_rc=manifest_rc,
                    pull_rc=pull_rc,
                    buildx_inspect_rc=buildx_inspect_rc,
                    buildx_rc=buildx_rc,
                    base_digest=base_digest,
                    base_revision=base_revision,
                ),
            )
            _write_stub(bin_dir, "curl", _CURL_BODY)

            log_path = tmp_path / "calls.jsonl"
            env: dict[str, str] = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": str(tmp_path),
                "TEST_CALL_LOG": str(log_path),
                "BUILDKITE_COMMIT": "deadbeef",
                "BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-ci",
                "ACCESS_TOKEN": "fake-token",
                **repo_env,
            }
            for key, value in (extra_env or {}).items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            script = repo_dir / ".buildkite" / "scripts" / "setup_docker_env.sh"
            proc = subprocess.run(
                ["bash", str(script), target],
                cwd=repo_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, read_calls(log_path)

    def test_ci_image_prod_is_published_for_the_prod_target_only(self) -> None:
        given = "example.com/vllm-torchtpu-prod@sha256:" + "3" * 64
        proc, calls = self._run(
            target="prod", manifest_rc=0, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(
            _docker_calls(calls, "manifest"), [["manifest", "inspect", given]]
        )
        self.assertEqual(_docker_calls(calls, "build"), [])
        self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG-prod", given)])
        # A missing image stops the build.
        proc, calls = self._run(
            target="prod", manifest_rc=1, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("CI_IMAGE_PROD", proc.stderr)
        self.assertEqual(_meta_sets(calls), [])
        # The dev target ignores it: alone, dev still resolves its own image.
        proc, calls = self._run(
            target="dev", manifest_rc=0, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(
            _meta_sets(calls), [("CI_IMAGE_TAG", f"{_IMAGE_REPO}:deadbeef-vllmsha123")]
        )
        # With both set, as the triggers do, dev uses CI_IMAGE.
        dev = f"{_IMAGE_REPO}@sha256:{'d' * 64}"
        proc, calls = self._run(
            target="dev",
            manifest_rc=0,
            extra_env={"CI_IMAGE": dev, "CI_IMAGE_PROD": given},
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", dev)])

    def test_non_canary_reuses_registry_image_without_building(self) -> None:
        for target, expected_key, expected_tag in (
            ("dev", "CI_IMAGE_TAG", f"{_IMAGE_REPO}:deadbeef-vllmsha123"),
            ("prod", "CI_IMAGE_TAG-prod", f"{_IMAGE_REPO}:deadbeef-vllmsha123-prod"),
        ):
            with self.subTest(target=target):
                proc, calls = self._run(target=target, meta_leg="", manifest_rc=0)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(
                    _docker_calls(calls, "manifest"),
                    [["manifest", "inspect", expected_tag]],
                )
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_curl_urls(calls), [])
                self.assertEqual(_meta_sets(calls), [(expected_key, expected_tag)])

    def test_cleanup_preserves_bounded_buildkit_cache(self) -> None:
        proc, calls = self._run(target="dev", meta_leg="", manifest_rc=0)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        [prune] = _docker_calls(calls, "builder")
        self.assertEqual(prune[:3], ["builder", "prune", "-f"])
        idx = prune.index("--keep-storage")
        keep = prune[idx + 1]
        self.assertTrue(keep.endswith("GB"), msg=f"unexpected keep-storage: {keep}")
        self.assertGreaterEqual(int(keep[:-2]), 10)

    def test_non_canary_untrusted_builds_never_write_shared_cache(self) -> None:
        cases = [
            ("pr_dev", "dev", "CI_IMAGE_TAG", {"BUILDKITE_PULL_REQUEST": "4878"}),
            (
                "pr_prod",
                "prod",
                "CI_IMAGE_TAG-prod",
                {"BUILDKITE_PULL_REQUEST": "4878"},
            ),
            # Unset BUILDKITE_PULL_REQUEST fails closed even on main.
            ("unset_pr_var", "dev", "CI_IMAGE_TAG", {"BUILDKITE_BRANCH": "main"}),
            # Non-PR feature branch builds (e.g. vllm-torchtpu-dev) never write.
            (
                "feature_branch",
                "dev",
                "CI_IMAGE_TAG",
                {"BUILDKITE_PULL_REQUEST": "false", "BUILDKITE_BRANCH": "feat/test"},
            ),
        ]
        for label, target, expected_key, extra_env in cases:
            suffix = "" if target == "dev" else f"-{target}"
            expected_tag = f"{_IMAGE_REPO}:deadbeef-vllmsha123{suffix}"
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target, meta_leg="", manifest_rc=1, extra_env=extra_env
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [build] = _docker_calls(calls, "build")
                cache_ref = f"{_IMAGE_REPO}:buildcache-{target}"
                self.assertIn("--cache-from", build)
                self.assertIn(f"type=registry,ref={cache_ref}", build)
                self.assertNotIn("--cache-to", build)
                self.assertIn("--push", build)
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
                self.assertEqual(_meta_sets(calls), [(expected_key, expected_tag)])

    def test_non_canary_trusted_build_writes_shared_cache(self) -> None:
        cases = [
            ("main_dev", "dev", "CI_IMAGE_TAG", {"BUILDKITE_BRANCH": "main"}, False),
            (
                "main_prod",
                "prod",
                "CI_IMAGE_TAG-prod",
                {"BUILDKITE_BRANCH": "main"},
                False,
            ),
            (
                "nightly_main_dev",
                "dev",
                "CI_IMAGE_TAG",
                {"NIGHTLY": "1", "BUILDKITE_BRANCH": "main"},
                True,
            ),
            (
                "release_dev",
                "dev",
                "CI_IMAGE_TAG",
                {"BUILDKITE_BRANCH": "releases/v0.34.0"},
                True,
            ),
            (
                "merge_queue_dev",
                "dev",
                "CI_IMAGE_TAG",
                {
                    "BUILDKITE_BRANCH": "gh-readonly-queue/main/pr-4878-deadbeef",
                    "BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "main",
                },
                False,
            ),
        ]
        for label, target, expected_key, branch_env, expect_no_cache in cases:
            suffix = "" if target == "dev" else f"-{target}"
            expected_tag = f"{_IMAGE_REPO}:deadbeef-vllmsha123{suffix}"
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target,
                    meta_leg="",
                    manifest_rc=1,
                    extra_env={"BUILDKITE_PULL_REQUEST": "false", **branch_env},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [build] = _docker_calls(calls, "build")
                cache_ref = f"{_IMAGE_REPO}:buildcache-{target}"
                self.assertEqual("--no-cache" in build, expect_no_cache)
                if expect_no_cache:
                    self.assertNotIn("--cache-from", build)
                else:
                    self.assertIn("--cache-from", build)
                    self.assertIn(f"type=registry,ref={cache_ref}", build)
                self.assertIn("--cache-to", build)
                self.assertIn(
                    f"type=registry,ref={cache_ref},mode=max,"
                    "image-manifest=true,oci-mediatypes=true",
                    build,
                )
                self.assertIn("--push", build)
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
                self.assertEqual(_meta_sets(calls), [(expected_key, expected_tag)])

    def test_non_canary_build_cache_policy(self) -> None:
        cases: list[tuple[str, str, dict[str, str], bool]] = [
            (
                "pr_uses_cache",
                "dev",
                {"BUILDKITE_PULL_REQUEST": "123", "BUILDKITE_BRANCH": "feat/fast"},
                False,
            ),
            (
                "pr_from_release_branch_name_uses_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "123",
                    "BUILDKITE_BRANCH": "releases/v0.30.0",
                },
                False,
            ),
            (
                "merge_queue_uses_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "releases/v0.30.0",
                    "BUILDKITE_BRANCH": "releases/v0.30.0",
                },
                False,
            ),
            (
                "post_merge_main_uses_cache",
                "dev",
                {"BUILDKITE_PULL_REQUEST": "false", "BUILDKITE_BRANCH": "main"},
                False,
            ),
            (
                "non_release_tag_uses_cache",
                "dev",
                {"BUILDKITE_PULL_REQUEST": "false", "BUILDKITE_TAG": "dev-snapshot"},
                False,
            ),
            (
                "nightly_dev_uses_no_cache",
                "dev",
                {
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                },
                True,
            ),
            (
                "nightly_prod_uses_no_cache",
                "prod",
                {
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                },
                True,
            ),
            (
                "release_branch_uses_no_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "releases/v0.30.0",
                },
                True,
            ),
            (
                "release_tag_uses_no_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_TAG": "v0.30.0rc1",
                },
                True,
            ),
        ]
        for label, target, extra_env, expect_no_cache in cases:
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target,
                    meta_leg="",
                    manifest_rc=1,
                    extra_env=extra_env,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [build] = _docker_calls(calls, "build")
                self.assertEqual("--no-cache" in build, expect_no_cache)
                self.assertEqual("--cache-from" in build, not expect_no_cache)

    def test_canary_base_image_build_cache_policy(self) -> None:
        for label, extra_env, expect_no_cache in (
            (
                "pr_canary_base_uses_cache",
                {
                    "BUILDKITE_PULL_REQUEST": "123",
                    "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9",
                },
                False,
            ),
            (
                "nightly_canary_base_uses_no_cache",
                {
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                    "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9",
                },
                True,
            ),
        ):
            with self.subTest(case=label):
                proc, calls = self._run(
                    target="dev",
                    meta_leg="torch-tpu",
                    manifest_rc=1,
                    pull_rc=1,
                    extra_env=extra_env,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 2)
                self.assertEqual("--no-cache" in builds[0], expect_no_cache)
                self.assertEqual("--cache-from" in builds[0], not expect_no_cache)
                self.assertNotIn("--no-cache", builds[1])

        with self.subTest(case="nightly_canary_reuses_prebuilt_base_when_pulled"):
            proc, calls = self._run(
                target="dev",
                meta_leg="torch-tpu",
                manifest_rc=0,
                pull_rc=0,
                extra_env={
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                    "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9",
                },
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            [delta_build] = _docker_calls(calls, "build")
            self.assertIn("docker/Dockerfile.override", delta_build)
            self.assertNotIn("--no-cache", delta_build)

    def test_registry_reuse_skipped_for_nightly_and_release_builds(self) -> None:
        cases: list[tuple[str, str, dict[str, str], bool]] = [
            (
                "pr_reuses_registry_image",
                "dev",
                {"BUILDKITE_PULL_REQUEST": "123", "BUILDKITE_BRANCH": "feat/fast"},
                False,
            ),
            (
                "post_merge_main_reuses_registry_image",
                "dev",
                {"BUILDKITE_PULL_REQUEST": "false", "BUILDKITE_BRANCH": "main"},
                False,
            ),
            (
                "merge_queue_reuses_registry_image",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "releases/v0.30.0",
                    "BUILDKITE_BRANCH": "releases/v0.30.0",
                },
                False,
            ),
            (
                "nightly_dev_rebuilds_with_no_cache",
                "dev",
                {
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                },
                True,
            ),
            (
                "nightly_prod_rebuilds_with_no_cache",
                "prod",
                {
                    "NIGHTLY": "1",
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "main",
                },
                True,
            ),
            (
                "release_branch_rebuilds_with_no_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_BRANCH": "releases/v0.30.0",
                },
                True,
            ),
            (
                "release_tag_rebuilds_with_no_cache",
                "dev",
                {
                    "BUILDKITE_PULL_REQUEST": "false",
                    "BUILDKITE_TAG": "v0.30.0rc1",
                },
                True,
            ),
        ]
        for label, target, extra_env, expect_rebuild in cases:
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target,
                    meta_leg="",
                    manifest_rc=0,
                    extra_env=extra_env,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                builds = _docker_calls(calls, "build")
                self.assertEqual(_docker_calls(calls, "push"), [])
                if expect_rebuild:
                    self.assertEqual(len(builds), 1)
                    self.assertIn("--no-cache", builds[0])
                    self.assertNotIn("--cache-from", builds[0])
                    self.assertIn("--push", builds[0])
                else:
                    self.assertEqual(builds, [])

    def test_release_tag_regex_matches_bootstrap(self) -> None:
        lib_sh = _REPO_ROOT / ".buildkite" / "release" / "lib.sh"
        shell_regex = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" && printf "%s" "$RELEASE_TAG_REGEX"',
                "_",
                str(lib_sh),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        bootstrap_regex = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "import bootstrap; print(bootstrap._RELEASE_TAG_RE.pattern, end='')",
                str(_REPO_ROOT / ".buildkite" / "scripts"),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        self.assertEqual(shell_regex, bootstrap_regex)

    def test_single_leg_selection_override_and_metadata(self) -> None:
        cases = [
            # Standard canary pipeline: bootstrap meta-data selects leg.
            {
                "name": "meta_torch_tpu_dev_index",
                "target": "dev",
                "meta_leg": "torch-tpu",
                "env": {},
                "pkg": "torch-tpu",
                "ver": "0.2.0.dev20261122+abc",
                "curl_suffix": "/torch-tpu/",
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-torch-tpu_0.2.0.dev20261122_abc"
                ],
                "meta_key": "CI_IMAGE_TAG",
                "ver_key": "TORCH_TPU_VERSION",
            },
            # tpu-sync without TPU_SYNC_TORCH_VERSION_OVERRIDE queries the
            # torch-tpu Artifact Registry /tpu-sync-torch/ index.
            {
                "name": "meta_tpu_sync_dev_index",
                "target": "dev",
                "meta_leg": "tpu-sync",
                "env": {},
                "pkg": "tpu-sync-torch",
                "ver": "0.0.1.dev20261122",
                "curl_suffix": "/tpu-sync-torch/",
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-tpu-sync_0.0.1.dev20261122",
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-tpu-sync-torch_0.0.1.dev20261122",
                ],
                "meta_key": "CI_IMAGE_TAG",
                "ver_key": "TPU_SYNC_TORCH_VERSION",
            },
            # Explicit version override skips querying the Artifact Registry index.
            {
                "name": "meta_tpu_sync_with_override",
                "target": "dev",
                "meta_leg": "tpu-sync",
                "env": {"TPU_SYNC_TORCH_VERSION_OVERRIDE": "0.0.1.dev20261123"},
                "pkg": "tpu-sync-torch",
                "ver": "0.0.1.dev20261123",
                "curl_suffix": None,
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-tpu-sync_0.0.1.dev20261123",
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-tpu-sync-torch_0.0.1.dev20261123",
                ],
                "meta_key": "CI_IMAGE_TAG",
                "ver_key": "TPU_SYNC_TORCH_VERSION",
            },
            {
                "name": "meta_torch_tpu_with_override",
                "target": "dev",
                "meta_leg": "torch-tpu",
                "env": {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9"},
                "pkg": "torch-tpu",
                "ver": "0.2.0.dev9",
                "curl_suffix": None,
                "pushes": [f"{_IMAGE_REPO}:deadbeef-vllmsha123-torch-tpu_0.2.0.dev9"],
                "meta_key": "CI_IMAGE_TAG",
                "ver_key": "TORCH_TPU_VERSION",
            },
            # Canary builds always build the delta image even when the base tag
            # is already in the registry.
            {
                "name": "canary_ignores_manifest_reuse",
                "target": "dev",
                "meta_leg": "torch-tpu",
                "manifest_rc": 0,
                "env": {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9"},
                "pkg": "torch-tpu",
                "ver": "0.2.0.dev9",
                "curl_suffix": None,
                "pushes": [f"{_IMAGE_REPO}:deadbeef-vllmsha123-torch-tpu_0.2.0.dev9"],
                "meta_key": "CI_IMAGE_TAG",
                "ver_key": "TORCH_TPU_VERSION",
            },
            # Prod target publishes CI_IMAGE_TAG-prod without overwriting
            # CI_IMAGE_TAG for both legs.
            {
                "name": "prod_torch_tpu",
                "target": "prod",
                "meta_leg": "torch-tpu",
                "env": {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev1"},
                "pkg": "torch-tpu",
                "ver": "0.2.0.dev1",
                "curl_suffix": None,
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-prod-torch-tpu_0.2.0.dev1"
                ],
                "meta_key": "CI_IMAGE_TAG-prod",
                "ver_key": "TORCH_TPU_VERSION",
            },
            {
                "name": "prod_tpu_sync",
                "target": "prod",
                "meta_leg": "tpu-sync",
                "env": {"TPU_SYNC_TORCH_VERSION_OVERRIDE": "0.0.1.dev2"},
                "pkg": "tpu-sync-torch",
                "ver": "0.0.1.dev2",
                "curl_suffix": None,
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-prod-tpu-sync_0.0.1.dev2",
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-prod-tpu-sync-torch_0.0.1.dev2",
                ],
                "meta_key": "CI_IMAGE_TAG-prod",
                "ver_key": "TPU_SYNC_TORCH_VERSION",
            },
        ]

        for case in cases:
            with self.subTest(case=case["name"]):
                proc, calls = self._run(
                    target=str(case["target"]),
                    meta_leg=str(case["meta_leg"]),
                    manifest_rc=int(case.get("manifest_rc", 1)),
                    extra_env=dict(case["env"]),
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

                urls = _curl_urls(calls)
                if case["curl_suffix"] is None:
                    self.assertEqual(urls, [])
                else:
                    self.assertEqual(len(urls), 1)
                    self.assertTrue(urls[0].endswith(str(case["curl_suffix"])))

                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 1)
                self.assertIn(f"OVERRIDE_PACKAGE={case['pkg']}", builds[0])
                self.assertIn(f"OVERRIDE_VERSION={case['ver']}", builds[0])

                pushes = [args[1] for args in _docker_calls(calls, "push")]
                self.assertEqual(pushes, case["pushes"])

                self.assertEqual(
                    _meta_sets(calls),
                    [
                        (case["meta_key"], case["pushes"][0]),
                        (case["ver_key"], case["ver"]),
                    ],
                )

    def test_invalid_leg_and_mismatched_version_overrides_fail_fast(self) -> None:
        cases = [
            (
                "invalid_meta_leg",
                "bogus",
                {},
                "Unsupported TORCHTPU_NIGHTLY_LEG 'bogus'",
            ),
            (
                "torch_tpu_with_tpu_sync_override",
                "torch-tpu",
                {"TPU_SYNC_TORCH_VERSION_OVERRIDE": "0.0.1.dev1"},
                "TPU_SYNC_TORCH_VERSION_OVERRIDE is set",
            ),
            (
                "tpu_sync_with_torch_tpu_override",
                "tpu-sync",
                {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev1"},
                "TORCH_TPU_VERSION_OVERRIDE is set",
            ),
            (
                "both_overrides_with_leg",
                "torch-tpu",
                {
                    "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev1",
                    "TPU_SYNC_TORCH_VERSION_OVERRIDE": "0.0.1.dev1",
                },
                "set only one version override per build",
            ),
            (
                "override_without_meta_leg",
                "",
                {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev1"},
                "without TORCHTPU_NIGHTLY_LEG metadata",
            ),
        ]
        for label, meta_leg, extra_env, err_substr in cases:
            with self.subTest(case=label):
                proc, calls = self._run(
                    meta_leg=meta_leg, manifest_rc=0, extra_env=extra_env
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(err_substr, proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_meta_sets(calls), [])

    def test_unsupported_target_fails_fast(self) -> None:
        for target in ("ci", "omni"):
            with self.subTest(target=target):
                proc, calls = self._run(target=target, meta_leg="", manifest_rc=0)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(
                    f"Unsupported target '{target}'; expected dev or prod.",
                    proc.stderr,
                )
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_meta_sets(calls), [])

    def test_base_image_override_layers_the_wheel_over_the_lkg_image(self) -> None:
        lkg_repo = (
            "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/"
            "vllm-torchtpu/vllm-torchtpu-dev"
        )
        digest = "sha256:" + "ab12" * 16
        delta = f"{_IMAGE_REPO}:base-ab12ab12ab12-torch-tpu_0.2.0.dev20261122_abc"
        for label, override, pinned in (
            ("tag", f"{lkg_repo}:lkg", f"{lkg_repo}@{digest}"),
            ("digest", f"{lkg_repo}@{digest}", f"{lkg_repo}@{digest}"),
            # A registry port is not a tag.
            ("port_no_tag", "localhost:5000/img", f"localhost:5000/img@{digest}"),
            ("port_and_tag", "localhost:5000/img:lkg", f"localhost:5000/img@{digest}"),
        ):
            with self.subTest(case=label):
                proc, calls = self._run(
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": override},
                    base_digest=digest,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                # Even a digest reference is resolved, so a missing one fails;
                # the commit label is then read from the pinned digest, never
                # the mutable tag.
                self.assertEqual(
                    [c[:4] for c in _docker_calls(calls, "buildx")],
                    [
                        ["buildx", "imagetools", "inspect", override],
                        ["buildx", "imagetools", "inspect", pinned],
                    ],
                )
                # The per-commit base is neither pulled nor built.
                self.assertEqual(_docker_calls(calls, "pull"), [])
                [build] = _docker_calls(calls, "build")
                self.assertIn(f"BASE_IMAGE={pinned}", build)
                self.assertEqual(
                    [args[1] for args in _docker_calls(calls, "push")], [delta]
                )
                self.assertEqual(
                    _meta_sets(calls),
                    [
                        ("CI_IMAGE_TAG", delta),
                        ("TORCH_TPU_VERSION", "0.2.0.dev20261122+abc"),
                    ],
                )
                notes = [
                    c["args"][-1]
                    for c in calls
                    if c["cmd"] == "buildkite-agent"
                    and c["args"][:1] == ["annotate"]
                    and "canary-base-image" in c["args"]
                ]
                self.assertEqual(len(notes), 1)
                self.assertIn(pinned, notes[0])

    def test_base_image_override_fails_fast(self) -> None:
        for label, target, meta_leg, digest, err_substr in (
            ("no_leg", "dev", "", "sha256:" + "0" * 64, "not a torch-tpu or tpu-sync"),
            ("missing_image", "dev", "tpu-sync", "", "Could not resolve"),
            ("bad_digest", "dev", "tpu-sync", "latest", "not a sha256 digest"),
            ("with_ci_image", "dev", "tpu-sync", "sha256:" + "0" * 64, "not both"),
            # A misconfigured -prod build stops too, rather than ignoring the
            # override and building in full.
            ("prod_no_leg", "prod", "", "sha256:" + "0" * 64, "not a torch-tpu"),
            (
                "prod_with_ci_image",
                "prod",
                "tpu-sync",
                "sha256:" + "0" * 64,
                "not both",
            ),
        ):
            with self.subTest(case=label):
                extra_env = {"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"}
                if label.endswith("with_ci_image"):
                    extra_env["CI_IMAGE"] = "example.com/ci:tag"
                proc, calls = self._run(
                    target=target,
                    meta_leg=meta_leg,
                    manifest_rc=0,
                    extra_env=extra_env,
                    base_digest=digest,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(err_substr, proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_needs_the_images_commit(self) -> None:
        # The build has to be of the commit the base image was built from, so
        # its pipeline files and the image's code agree.
        for revision, why in (
            ("0ldc0mmit", "was built from commit '0ldc0mmit'"),
            ("", "<no org.opencontainers.image.revision label>"),
        ):
            with self.subTest(revision=revision):
                proc, calls = self._run(
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    base_revision=revision,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(why, proc.stderr)
                self.assertIn("Run the canary at the image's commit", proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_needs_the_pinned_vllm(self) -> None:
        # The image has this commit's pinned vLLM; a build asking for another
        # (VLLM_COMMIT_HASH_OVERRIDE) would credit the pinned one's results to
        # it. Every target stops, so a NIGHTLY=1 -prod build doesn't run in full.
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                proc, calls = self._run(
                    target=target,
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    vllm_commit="0123456789abcdef0123456789abcdef01234567",
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(f"has the pinned vLLM {_PINNED_VLLM}", proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_keeps_prod_per_commit(self) -> None:
        # A canary's -prod build (NIGHTLY=1) ignores the override and layers
        # over this commit's own image.
        for target in ("prod",):
            with self.subTest(target=target):
                base = f"{_IMAGE_REPO}:deadbeef-{_PINNED_VLLM}-{target}"
                delta = f"{base}-torch-tpu_0.2.0.dev20261122_abc"
                proc, calls = self._run(
                    target=target,
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(_docker_calls(calls, "buildx"), [])
                [build] = _docker_calls(calls, "build")
                self.assertIn(f"BASE_IMAGE={base}", build)
                self.assertEqual(
                    _meta_sets(calls),
                    [
                        (f"CI_IMAGE_TAG-{target}", delta),
                        ("TORCH_TPU_VERSION", "0.2.0.dev20261122+abc"),
                    ],
                )

    def test_true_main_fresh_build_labels_and_publishes_main_tags(self) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix="main",
                    manifest_rc=1,
                    extra_env={"BUILDKITE_COMMIT": _FULL_COMMIT},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 1)
                self.assertEqual(
                    _build_labels(builds[0]), [f"{_REVISION_LABEL}={_FULL_COMMIT}"]
                )
                self.assertIn("--push", builds[0])
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [
                        _expected_marker_inspect_call("main", base_tag),
                        _expected_marker_tag_call("main", base_tag),
                    ],
                )
                self.assertEqual(_annotations(calls), [])
                subcmds = [
                    c["args"][0]
                    for c in calls
                    if c["cmd"] == "docker"
                    and isinstance(c["args"], list)
                    and c["args"]
                ]
                self.assertLess(subcmds.index("build"), subcmds.index("buildx"))
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_true_main_reuse_fast_path_publishes_main_tags_without_building(
        self,
    ) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix="main",
                    manifest_rc=0,
                    extra_env={"BUILDKITE_COMMIT": _FULL_COMMIT},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(
                    _docker_calls(calls, "manifest"),
                    [["manifest", "inspect", base_image]],
                )
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [
                        _expected_marker_inspect_call("main", base_tag),
                        _expected_marker_tag_call("main", base_tag),
                    ],
                )
                self.assertEqual(_annotations(calls), [])
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_existing_marker_tag_skips_retag(self) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix="main",
                    manifest_rc=0,
                    buildx_inspect_rc=0,
                    extra_env={"BUILDKITE_COMMIT": _FULL_COMMIT},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn("already exists; skipping re-tag", proc.stdout)
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [_expected_marker_inspect_call("main", base_tag)],
                )
                self.assertEqual(_annotations(calls), [])
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_rebuild_with_existing_marker_updates_marker_tag(self) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix="main",
                    manifest_rc=0,
                    buildx_inspect_rc=0,
                    extra_env={
                        "BUILDKITE_COMMIT": _FULL_COMMIT,
                        "CI_IMAGE_REBUILD": "1",
                    },
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 1)
                self.assertIn("--push", builds[0])
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [_expected_marker_tag_call("main", base_tag)],
                )
                subcmds = [
                    c["args"][0]
                    for c in calls
                    if c["cmd"] == "docker"
                    and isinstance(c["args"], list)
                    and c["args"]
                ]
                self.assertLess(subcmds.index("build"), subcmds.index("buildx"))
                self.assertEqual(_annotations(calls), [])
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_marker_tag_publish_failure_warns_and_keeps_build_green(self) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix="main",
                    manifest_rc=0,
                    buildx_inspect_rc=1,
                    buildx_rc=1,
                    extra_env={"BUILDKITE_COMMIT": _FULL_COMMIT},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn("Failed to publish CI marker tag", proc.stderr)
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [
                        _expected_marker_inspect_call("main", base_tag),
                        _expected_marker_tag_call("main", base_tag),
                    ],
                )
                self.assertEqual(_annotations(calls), [])
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_main_marker_tag_checks_origin_main_ancestry(self) -> None:
        cases = (
            ("origin_main_tip_publishes", "main_tip", True),
            ("strict_ancestor_publishes", "ancestor", True),
            ("non_ancestor_warns_and_skips", "non_ancestor", False),
            ("unknown_commit_warns_and_skips", "unknown", False),
        )
        for name, commit_kind, should_publish in cases:
            with self.subTest(case=name):
                selected_commit: dict[str, str] = {}

                def setup_repo(
                    repo_dir: pathlib.Path,
                    kind: str = commit_kind,
                    holder: dict[str, str] = selected_commit,
                ) -> dict[str, str]:
                    ancestor_sha, main_tip_sha, non_ancestor_sha = (
                        _init_git_repo_with_origin_main(repo_dir)
                    )
                    commits = {
                        "ancestor": ancestor_sha,
                        "main_tip": main_tip_sha,
                        "non_ancestor": non_ancestor_sha,
                        "unknown": _FULL_COMMIT,
                    }
                    sha = commits[kind]
                    holder["sha"] = sha
                    return {"BUILDKITE_COMMIT": sha}

                _run_and_assert_main_ancestry_marker(
                    self,
                    setup_repo=setup_repo,
                    selected_commit=selected_commit,
                    should_publish=should_publish,
                )

    def test_main_marker_tag_refreshes_stale_and_shallow_origin_main(self) -> None:
        cases = (
            (
                "stale_origin_main_refreshes_and_publishes",
                False,
                0,
                "main_tip",
                True,
            ),
            (
                "shallow_ancestor_within_20_refreshes_and_publishes",
                True,
                0,
                "ancestor",
                True,
            ),
            (
                "shallow_ancestor_beyond_20_deepens_and_publishes",
                True,
                24,
                "ancestor",
                True,
            ),
            (
                "shallow_non_ancestor_still_skips_after_deepening",
                True,
                0,
                "non_ancestor",
                False,
            ),
            (
                "non_ancestor_still_skips_after_refresh",
                False,
                0,
                "non_ancestor",
                False,
            ),
        )
        for name, shallow, extra_commits, commit_kind, should_publish in cases:
            with self.subTest(case=name):
                selected_commit: dict[str, str] = {}

                def setup_repo(
                    repo_dir: pathlib.Path,
                    is_shallow: bool = shallow,
                    extra_main_commits: int = extra_commits,
                    kind: str = commit_kind,
                    holder: dict[str, str] = selected_commit,
                ) -> dict[str, str]:
                    home_dir = repo_dir.parent
                    bare_origin = home_dir / "origin.git"
                    seed_repo = home_dir / "seed"
                    bare_origin.mkdir()
                    seed_repo.mkdir()
                    _run_git(bare_origin, "init", "-q", "--bare", home_dir=home_dir)
                    _run_git(
                        bare_origin,
                        "symbolic-ref",
                        "HEAD",
                        "refs/heads/main",
                        home_dir=home_dir,
                    )
                    ancestor_sha, main_tip_sha, non_ancestor_sha = (
                        _init_git_repo_with_origin_main(
                            seed_repo, extra_main_commits=extra_main_commits
                        )
                    )
                    _run_git(
                        seed_repo,
                        "remote",
                        "add",
                        "origin",
                        str(bare_origin),
                        home_dir=home_dir,
                    )
                    _run_git(
                        seed_repo, "push", "-q", "origin", "main", home_dir=home_dir
                    )
                    _run_git(
                        seed_repo, "push", "-q", "origin", "side", home_dir=home_dir
                    )

                    clone_args = ["clone", "-q", "-b", "main"]
                    if is_shallow:
                        clone_args.extend(["--depth", "1"])
                    clone_args.extend([f"file://{bare_origin}", str(repo_dir / "git")])
                    _run_git(home_dir, *clone_args, home_dir=home_dir)
                    shutil.move(str(repo_dir / "git" / ".git"), str(repo_dir / ".git"))
                    shutil.rmtree(repo_dir / "git")

                    if is_shallow:
                        target_fetch = (
                            non_ancestor_sha if kind == "non_ancestor" else ancestor_sha
                        )
                        _run_git(
                            repo_dir,
                            "fetch",
                            "-q",
                            "--depth",
                            "1",
                            "origin",
                            target_fetch,
                            home_dir=home_dir,
                        )
                    else:
                        _run_git(
                            repo_dir,
                            "update-ref",
                            "refs/remotes/origin/main",
                            ancestor_sha,
                            home_dir=home_dir,
                        )
                        _run_git(
                            repo_dir,
                            "fetch",
                            "-q",
                            "origin",
                            non_ancestor_sha,
                            home_dir=home_dir,
                        )

                    commits = {
                        "ancestor": ancestor_sha,
                        "main_tip": main_tip_sha,
                        "non_ancestor": non_ancestor_sha,
                    }
                    sha = commits[kind]
                    self.assertTrue(
                        _run_git(
                            repo_dir,
                            "rev-parse",
                            "--verify",
                            "--quiet",
                            "refs/remotes/origin/main^{commit}",
                            home_dir=home_dir,
                        ).stdout.strip()
                    )
                    self.assertEqual(
                        _run_git(
                            repo_dir,
                            "rev-parse",
                            "--is-shallow-repository",
                            home_dir=home_dir,
                        ).stdout.strip(),
                        "true" if is_shallow else "false",
                    )
                    pre_check = _run_git(
                        repo_dir,
                        "merge-base",
                        "--is-ancestor",
                        "--",
                        sha,
                        "refs/remotes/origin/main",
                        home_dir=home_dir,
                        check=False,
                    )
                    self.assertNotEqual(
                        pre_check.returncode,
                        0,
                        msg=(
                            "Expected commit not to be an ancestor of "
                            "origin/main before refresh"
                        ),
                    )
                    holder["sha"] = sha
                    return {"BUILDKITE_COMMIT": sha}

                _run_and_assert_main_ancestry_marker(
                    self,
                    setup_repo=setup_repo,
                    selected_commit=selected_commit,
                    should_publish=should_publish,
                )

    def test_short_commit_fresh_build_omits_revision_label(self) -> None:
        proc, calls = self._run(
            manifest_rc=1,
            extra_env={
                "BUILDKITE_BRANCH": "feat/local",
                "BUILDKITE_COMMIT": "deadbeef",
            },
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        builds = _docker_calls(calls, "build")
        self.assertEqual(len(builds), 1)
        self.assertEqual(_build_labels(builds[0]), [])
        self.assertEqual(_docker_calls(calls, "buildx"), [])

    def test_marker_tag_skips_when_prefix_missing_invalid_or_ineligible(self) -> None:
        custom_image = f"{_IMAGE_REPO}:prebuilt-image"
        skip_cases: tuple[tuple[str, str, str, dict[str, str], str | None], ...] = (
            (
                "missing_prefix_ignores_main_env",
                "dev",
                "",
                {
                    "BUILDKITE_BRANCH": "main",
                    "BUILDKITE_COMMIT": _FULL_COMMIT,
                },
                None,
            ),
            (
                "short_8char_commit_skipped",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": "deadbeef"},
                None,
            ),
            (
                "short_39char_commit_skipped",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": "a" * 39},
                None,
            ),
            (
                "long_41char_commit_skipped",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": "a" * 41},
                None,
            ),
            (
                "uppercase_40char_commit_skipped",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": "A" * 40},
                None,
            ),
            (
                "non_hex_commit_skipped",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": "HEAD"},
                None,
            ),
            (
                "invalid_prefix_warns_and_skips",
                "dev",
                "bogus",
                {"BUILDKITE_COMMIT": _FULL_COMMIT},
                "Ignoring invalid CI_IMAGE_MARKER_PREFIX 'bogus'",
            ),
            (
                "pr_prefix_warns_and_skips",
                "dev",
                "pr-4321",
                {"BUILDKITE_COMMIT": _FULL_COMMIT},
                "Ignoring invalid CI_IMAGE_MARKER_PREFIX 'pr-4321'",
            ),
            (
                "ci_image_override_dev",
                "dev",
                "main",
                {"BUILDKITE_COMMIT": _FULL_COMMIT, "CI_IMAGE": custom_image},
                None,
            ),
            (
                "ci_image_override_prod",
                "prod",
                "main",
                {"BUILDKITE_COMMIT": _FULL_COMMIT, "CI_IMAGE": custom_image},
                None,
            ),
        )
        for name, target, prefix, extra_env, warn_substr in skip_cases:
            with self.subTest(case=name):
                proc, calls = self._run(
                    target=target,
                    meta_marker_prefix=prefix,
                    manifest_rc=0,
                    extra_env=extra_env,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(_docker_calls(calls, "buildx"), [])
                if warn_substr is not None:
                    self.assertIn(warn_substr, proc.stderr)
                if name == "ci_image_override_dev":
                    self.assertEqual(
                        _meta_sets(calls), [("CI_IMAGE_TAG", custom_image)]
                    )

        with self.subTest(case="wheel_canary_labels_base_without_marker_tags"):
            proc, calls = self._run(
                meta_leg="torch-tpu",
                meta_marker_prefix="main",
                manifest_rc=1,
                pull_rc=1,
                extra_env={
                    "BUILDKITE_COMMIT": _FULL_COMMIT,
                    "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9",
                },
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(_docker_calls(calls, "buildx"), [])
            self.assertEqual(
                _build_labels(_docker_calls(calls, "build")[0]),
                [f"{_REVISION_LABEL}={_FULL_COMMIT}"],
            )


if __name__ == "__main__":
    unittest.main()
