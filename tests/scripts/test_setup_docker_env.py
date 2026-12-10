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

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Mapping

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_COPIED_FILES = (
    ".buildkite/scripts/setup_docker_env.sh",
    ".buildkite/scripts/cleanup_docker.sh",
    ".buildkite/release/lib.sh",
    "docker/build_image.sh",
)
_IMAGE_REPO = (
    "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/"
    "vllm-torchtpu-ci/vllm-torchtpu"
)
_FULL_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_REVISION_LABEL = "org.opencontainers.image.revision"

_STUB_TEMPLATE = """#!{python}
import json
import os
import pathlib
import sys

log_path = pathlib.Path(os.environ["TEST_CALL_LOG"])
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"cmd": {cmd!r}, "args": args}}) + "\\n")
{body}
"""

_AGENT_BODY = """
if args[:3] == ["meta-data", "get", "VLLM_COMMIT_HASH"]:
    print("vllmsha123")
elif args[:3] == ["meta-data", "get", "TORCHTPU_NIGHTLY_LEG"]:
    meta_leg = {meta_leg!r}
    if meta_leg:
        print(meta_leg)
elif args[:1] == ["annotate"]:
    sys.exit({annotate_rc})
"""

_DOCKER_BODY = """
# Simulate cleanup_docker.sh / manifest inspect / pull / build / push / buildx / rmi.
if args[:1] == ["manifest"]:
    sys.exit({manifest_rc})
if args[:1] == ["pull"]:
    sys.exit({pull_rc})
if args[:3] == ["buildx", "imagetools", "inspect"]:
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


def _write_stub(bin_dir: pathlib.Path, cmd: str, body: str) -> None:
    path = bin_dir / cmd
    path.write_text(
        _STUB_TEMPLATE.format(python=sys.executable, cmd=cmd, body=body.lstrip()),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _docker_calls(calls: list[dict[str, object]], subcmd: str) -> list[list[str]]:
    return [
        c["args"]
        for c in calls
        if c["cmd"] == "docker"
        and isinstance(c["args"], list)
        and c["args"][:1] == [subcmd]
    ]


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


def _init_git_repo_with_origin_main(
    repo_dir: pathlib.Path,
) -> tuple[str, str, str]:
    """Create a hermetic git repo with origin/main, an ancestor, and a side commit."""
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(repo_dir.parent),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }

    def run_git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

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
    run_git("init", "-q")
    run_git("symbolic-ref", "HEAD", "refs/heads/main")
    run_git(*commit_flags, "-m", "ancestor")
    ancestor_sha = run_git("rev-parse", "HEAD")
    run_git(*commit_flags, "-m", "main tip")
    main_tip_sha = run_git("rev-parse", "HEAD")
    run_git("update-ref", "refs/remotes/origin/main", main_tip_sha)
    run_git("checkout", "-q", "-b", "side", ancestor_sha)
    run_git(*commit_flags, "-m", "side commit")
    non_ancestor_sha = run_git("rev-parse", "HEAD")
    return ancestor_sha, main_tip_sha, non_ancestor_sha


def _meta_sets(calls: list[dict[str, object]]) -> list[tuple[str, str]]:
    return [
        (c["args"][2], c["args"][3])
        for c in calls
        if c["cmd"] == "buildkite-agent"
        and isinstance(c["args"], list)
        and c["args"][:2] == ["meta-data", "set"]
    ]


def _curl_urls(calls: list[dict[str, object]]) -> list[str]:
    return [
        str(c["args"][-1])
        for c in calls
        if c["cmd"] == "curl" and isinstance(c["args"], list)
    ]


class TestSetupDockerEnv(unittest.TestCase):
    """Verify non-canary reuse and single-leg canary overrides."""

    def _run(
        self,
        *,
        target: str = "dev",
        meta_leg: str = "",
        manifest_rc: int = 1,
        pull_rc: int = 0,
        buildx_inspect_rc: int = 1,
        buildx_rc: int = 0,
        annotate_rc: int = 0,
        extra_env: Mapping[str, str | None] | None = None,
        setup_repo: Callable[[pathlib.Path], dict[str, str]] | None = None,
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
                _AGENT_BODY.format(meta_leg=meta_leg, annotate_rc=annotate_rc),
            )
            _write_stub(
                bin_dir,
                "docker",
                _DOCKER_BODY.format(
                    manifest_rc=manifest_rc,
                    pull_rc=pull_rc,
                    buildx_inspect_rc=buildx_inspect_rc,
                    buildx_rc=buildx_rc,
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
            calls = (
                [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                ]
                if log_path.exists()
                else []
            )
            return proc, calls

    def test_non_canary_reuses_registry_image_without_building(self) -> None:
        for target, expected_key, expected_tag in (
            ("dev", "CI_IMAGE_TAG", f"{_IMAGE_REPO}:deadbeef-vllmsha123"),
            ("omni", "CI_IMAGE_TAG-omni", f"{_IMAGE_REPO}:deadbeef-vllmsha123-omni"),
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
            # Omni target publishes CI_IMAGE_TAG-omni without overwriting
            # CI_IMAGE_TAG for both legs.
            {
                "name": "omni_torch_tpu",
                "target": "omni",
                "meta_leg": "torch-tpu",
                "env": {"TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev1"},
                "pkg": "torch-tpu",
                "ver": "0.2.0.dev1",
                "curl_suffix": None,
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-omni-torch-tpu_0.2.0.dev1"
                ],
                "meta_key": "CI_IMAGE_TAG-omni",
                "ver_key": "TORCH_TPU_VERSION",
            },
            {
                "name": "omni_tpu_sync",
                "target": "omni",
                "meta_leg": "tpu-sync",
                "env": {"TPU_SYNC_TORCH_VERSION_OVERRIDE": "0.0.1.dev2"},
                "pkg": "tpu-sync-torch",
                "ver": "0.0.1.dev2",
                "curl_suffix": None,
                "pushes": [
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-omni-tpu-sync_0.0.1.dev2",
                    f"{_IMAGE_REPO}:deadbeef-vllmsha123-omni-tpu-sync-torch_0.0.1.dev2",
                ],
                "meta_key": "CI_IMAGE_TAG-omni",
                "ver_key": "TPU_SYNC_TORCH_VERSION",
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
        proc, calls = self._run(target="ci", meta_leg="", manifest_rc=0)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(
            "Unsupported target 'ci'; expected dev, omni, or prod.", proc.stderr
        )
        self.assertEqual(_docker_calls(calls, "build"), [])
        self.assertEqual(_meta_sets(calls), [])

    def test_true_main_fresh_build_labels_and_publishes_main_tags(self) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    manifest_rc=1,
                    extra_env={
                        "BUILDKITE_BRANCH": "main",
                        "BUILDKITE_COMMIT": _FULL_COMMIT,
                        "BUILDKITE_PULL_REQUEST": "false",
                        "BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-ci",
                    },
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 1)
                self.assertEqual(
                    _build_labels(builds[0]), [f"{_REVISION_LABEL}={_FULL_COMMIT}"]
                )
                self.assertEqual(
                    [args[1] for args in _docker_calls(calls, "push")], [base_image]
                )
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
                self.assertLess(subcmds.index("push"), subcmds.index("buildx"))
                self.assertEqual(
                    _meta_sets(calls), [(f"CI_IMAGE_TAG{suffix}", base_image)]
                )

    def test_true_main_reuse_fast_path_publishes_main_tags_without_building(
        self,
    ) -> None:
        for target, suffix, pr_env in (
            ("dev", "", {}),
            ("prod", "-prod", {"BUILDKITE_PULL_REQUEST": "false"}),
        ):
            with self.subTest(target=target):
                base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                proc, calls = self._run(
                    target=target,
                    manifest_rc=0,
                    extra_env={
                        "BUILDKITE_BRANCH": "main",
                        "BUILDKITE_COMMIT": _FULL_COMMIT,
                        **pr_env,
                    },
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
        base_tag = f"{_FULL_COMMIT}-vllmsha123"
        base_image = f"{_IMAGE_REPO}:{base_tag}"
        cases = (
            (
                "main_marker_exists",
                "main",
                {
                    "BUILDKITE_BRANCH": "main",
                    "BUILDKITE_COMMIT": _FULL_COMMIT,
                    "BUILDKITE_PULL_REQUEST": "false",
                },
            ),
            (
                "pr_marker_exists",
                "pr-4321",
                {
                    "BUILDKITE_BRANCH": "feat/topic",
                    "BUILDKITE_COMMIT": _FULL_COMMIT,
                    "BUILDKITE_PULL_REQUEST": "4321",
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "https://github.com/vllm-project/vllm-torchtpu.git"
                    ),
                    "BUILDKITE_PULL_REQUEST_LABELS": "run-ubench-eval",
                },
            ),
        )
        for name, prefix, extra_env in cases:
            with self.subTest(case=name):
                proc, calls = self._run(
                    manifest_rc=0,
                    buildx_inspect_rc=0,
                    extra_env=extra_env,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn("already exists; skipping re-tag", proc.stdout)
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [_expected_marker_inspect_call(prefix, base_tag)],
                )
                self.assertEqual(_annotations(calls), [])
                self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", base_image)])

    def test_marker_tag_publish_failure_warns_annotates_and_keeps_build_green(
        self,
    ) -> None:
        for target, suffix in (("dev", ""), ("prod", "-prod")):
            base_tag = f"{_FULL_COMMIT}-vllmsha123{suffix}"
            base_image = f"{_IMAGE_REPO}:{base_tag}"
            marker_image = f"{_IMAGE_REPO}:main-{base_tag}"
            for annotate_rc in (0, 1):
                with self.subTest(target=target, annotate_rc=annotate_rc):
                    proc, calls = self._run(
                        target=target,
                        manifest_rc=0,
                        buildx_inspect_rc=1,
                        buildx_rc=1,
                        annotate_rc=annotate_rc,
                        extra_env={
                            "BUILDKITE_BRANCH": "main",
                            "BUILDKITE_COMMIT": _FULL_COMMIT,
                        },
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
                    annotations = _annotations(calls)
                    self.assertEqual(len(annotations), 1)
                    self.assertEqual(
                        annotations[0][:5],
                        [
                            "annotate",
                            "--style",
                            "warning",
                            "--context",
                            f"ubench-marker-tag{suffix}",
                        ],
                    )
                    self.assertIn(marker_image, annotations[0][-1])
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

                proc, calls = self._run(
                    manifest_rc=0,
                    extra_env={
                        "BUILDKITE_BRANCH": "main",
                        "BUILDKITE_PULL_REQUEST": "false",
                    },
                    setup_repo=setup_repo,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                base_tag = f"{selected_commit['sha']}-vllmsha123"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                if should_publish:
                    self.assertEqual(
                        _docker_calls(calls, "buildx"),
                        [
                            _expected_marker_inspect_call("main", base_tag),
                            _expected_marker_tag_call("main", base_tag),
                        ],
                    )
                else:
                    self.assertIn("not an ancestor of origin/main", proc.stderr)
                    self.assertEqual(_docker_calls(calls, "buildx"), [])
                self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", base_image)])

    def test_main_marker_tag_refreshes_stale_and_shallow_origin_main(self) -> None:
        cases = (
            ("stale_origin_main_refreshes_and_publishes", False, "main_tip", True),
            ("shallow_ancestor_refreshes_and_publishes", True, "ancestor", True),
            ("non_ancestor_still_skips_after_refresh", False, "non_ancestor", False),
        )
        for name, shallow, commit_kind, should_publish in cases:
            with self.subTest(case=name):
                selected_commit: dict[str, str] = {}

                def setup_repo(
                    repo_dir: pathlib.Path,
                    is_shallow: bool = shallow,
                    kind: str = commit_kind,
                    holder: dict[str, str] = selected_commit,
                ) -> dict[str, str]:
                    git_env = {
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": str(repo_dir.parent),
                        "GIT_CONFIG_NOSYSTEM": "1",
                        "GIT_CONFIG_GLOBAL": "/dev/null",
                    }

                    def run_git(cwd: pathlib.Path, *args: str) -> str:
                        proc = subprocess.run(
                            ["git", *args],
                            cwd=cwd,
                            env=git_env,
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        return proc.stdout.strip()

                    bare_origin = repo_dir.parent / "origin.git"
                    seed_repo = repo_dir.parent / "seed"
                    bare_origin.mkdir()
                    seed_repo.mkdir()
                    run_git(bare_origin, "init", "-q", "--bare")
                    run_git(bare_origin, "symbolic-ref", "HEAD", "refs/heads/main")
                    ancestor_sha, main_tip_sha, non_ancestor_sha = (
                        _init_git_repo_with_origin_main(seed_repo)
                    )
                    run_git(seed_repo, "remote", "add", "origin", str(bare_origin))
                    run_git(seed_repo, "push", "-q", "origin", "main")
                    run_git(seed_repo, "push", "-q", "origin", "side")

                    clone_args = ["clone", "-q", "-b", "main"]
                    if is_shallow:
                        clone_args.extend(["--depth", "1"])
                    clone_args.extend([f"file://{bare_origin}", str(repo_dir / "git")])
                    run_git(repo_dir.parent, *clone_args)
                    shutil.move(str(repo_dir / "git" / ".git"), str(repo_dir / ".git"))
                    shutil.rmtree(repo_dir / "git")

                    if is_shallow:
                        run_git(
                            repo_dir,
                            "fetch",
                            "-q",
                            "--depth",
                            "1",
                            "origin",
                            ancestor_sha,
                        )
                    else:
                        run_git(
                            repo_dir,
                            "update-ref",
                            "refs/remotes/origin/main",
                            ancestor_sha,
                        )
                        run_git(repo_dir, "fetch", "-q", "origin", non_ancestor_sha)

                    commits = {
                        "ancestor": ancestor_sha,
                        "main_tip": main_tip_sha,
                        "non_ancestor": non_ancestor_sha,
                    }
                    sha = commits[kind]
                    self.assertTrue(
                        run_git(
                            repo_dir,
                            "rev-parse",
                            "--verify",
                            "--quiet",
                            "refs/remotes/origin/main^{commit}",
                        )
                    )
                    self.assertEqual(
                        run_git(repo_dir, "rev-parse", "--is-shallow-repository"),
                        "true" if is_shallow else "false",
                    )
                    pre_check = subprocess.run(
                        [
                            "git",
                            "merge-base",
                            "--is-ancestor",
                            "--",
                            sha,
                            "refs/remotes/origin/main",
                        ],
                        cwd=repo_dir,
                        env=git_env,
                        capture_output=True,
                        text=True,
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

                proc, calls = self._run(
                    manifest_rc=0,
                    extra_env={
                        "BUILDKITE_BRANCH": "main",
                        "BUILDKITE_PULL_REQUEST": "false",
                    },
                    setup_repo=setup_repo,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                base_tag = f"{selected_commit['sha']}-vllmsha123"
                base_image = f"{_IMAGE_REPO}:{base_tag}"
                if should_publish:
                    self.assertEqual(
                        _docker_calls(calls, "buildx"),
                        [
                            _expected_marker_inspect_call("main", base_tag),
                            _expected_marker_tag_call("main", base_tag),
                        ],
                    )
                else:
                    self.assertIn("not an ancestor of origin/main", proc.stderr)
                    self.assertEqual(_docker_calls(calls, "buildx"), [])
                self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", base_image)])

    def test_opt_in_non_fork_pr_publishes_pr_marker_tag(self) -> None:
        base_tag = f"{_FULL_COMMIT}-vllmsha123"
        base_image = f"{_IMAGE_REPO}:{base_tag}"
        for label, repo_url, labels in (
            (
                "https_repo_comma_labels",
                "https://github.com/vllm-project/vllm-torchtpu.git",
                "ready, run-ubench-eval",
            ),
            (
                "ssh_scp_repo_newline_labels",
                "git@github.com:vllm-project/vllm-torchtpu.git",
                "ready\nrun-ubench-eval\n",
            ),
            (
                "git_scheme_repo",
                "git://github.com/vllm-project/vllm-torchtpu.git",
                "run-ubench-eval",
            ),
            (
                "ssh_scheme_repo",
                "ssh://git@github.com/vllm-project/vllm-torchtpu.git",
                "run-ubench-eval",
            ),
            (
                "mixed_case_https_without_git_suffix",
                "HTTPS://GitHub.com/VLLM-Project/vLLM-TorchTPU",
                "run-ubench-eval",
            ),
            (
                "mixed_case_git_scheme_without_git_suffix",
                "git://GitHub.com/VLLM-Project/vllm-torchtpu/",
                "run-ubench-eval",
            ),
            (
                "mixed_case_ssh_scheme_without_git_suffix",
                "SSH://Git@GitHub.com/VLLM-Project/vLLM-TorchTPU",
                "run-ubench-eval",
            ),
        ):
            with self.subTest(case=label):
                proc, calls = self._run(
                    manifest_rc=0,
                    extra_env={
                        "BUILDKITE_BRANCH": "feat/topic",
                        "BUILDKITE_COMMIT": _FULL_COMMIT,
                        "BUILDKITE_PULL_REQUEST": "4321",
                        "BUILDKITE_PULL_REQUEST_REPO": repo_url,
                        "BUILDKITE_PULL_REQUEST_LABELS": labels,
                    },
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(
                    _docker_calls(calls, "buildx"),
                    [
                        _expected_marker_inspect_call("pr-4321", base_tag),
                        _expected_marker_tag_call("pr-4321", base_tag),
                    ],
                )
                self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", base_image)])

    def test_untrusted_or_unlabeled_pr_skips_pr_marker_tag(self) -> None:
        pr_base_env = {
            "BUILDKITE_BRANCH": "feat/topic",
            "BUILDKITE_COMMIT": _FULL_COMMIT,
            "BUILDKITE_PULL_REQUEST": "4321",
            "BUILDKITE_PULL_REQUEST_REPO": (
                "https://github.com/vllm-project/vllm-torchtpu.git"
            ),
            "BUILDKITE_PULL_REQUEST_LABELS": "ready,run-ubench-eval",
        }
        skip_cases = (
            ("missing_repo_fails_closed", {"BUILDKITE_PULL_REQUEST_REPO": ""}),
            (
                "https_fork_repo_rejected",
                {
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "https://github.com/external-fork/vllm-torchtpu.git"
                    )
                },
            ),
            (
                "fork_pr_named_main_with_opt_in_label",
                {
                    "BUILDKITE_BRANCH": "main",
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "https://github.com/external-fork/vllm-torchtpu.git"
                    ),
                },
            ),
            (
                "git_scheme_fork_repo_rejected",
                {
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "git://github.com/external-fork/vllm-torchtpu.git"
                    )
                },
            ),
            (
                "ssh_scheme_fork_repo_rejected",
                {
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "ssh://git@github.com/external-fork/vllm-torchtpu.git"
                    )
                },
            ),
            (
                "ssh_scheme_non_git_user_rejected",
                {
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "ssh://attacker@github.com/vllm-project/vllm-torchtpu.git"
                    )
                },
            ),
            (
                "non_github_host_rejected",
                {
                    "BUILDKITE_PULL_REQUEST_REPO": (
                        "https://evil.example.com/vllm-project/vllm-torchtpu.git"
                    )
                },
            ),
            (
                "bare_slug_without_scheme_rejected",
                {"BUILDKITE_PULL_REQUEST_REPO": "vllm-project/vllm-torchtpu"},
            ),
            ("missing_opt_in_label", {"BUILDKITE_PULL_REQUEST_LABELS": "ready"}),
            (
                "substring_label_not_matched",
                {"BUILDKITE_PULL_REQUEST_LABELS": "dry-run-ubench-eval-2"},
            ),
            (
                "non_numeric_pr",
                {"BUILDKITE_PULL_REQUEST": "not-a-number"},
            ),
            (
                "zero_pr_number",
                {"BUILDKITE_PULL_REQUEST": "0"},
            ),
            (
                "leading_zero_pr_number",
                {"BUILDKITE_PULL_REQUEST": "04321"},
            ),
            (
                "vllm_commit_override_on_opt_in_pr",
                {"VLLM_COMMIT_HASH_OVERRIDE": "abc123"},
            ),
            (
                "merge_queue_on_opt_in_pr",
                {"BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "main"},
            ),
            (
                "unset_pipeline_slug_on_opt_in_pr",
                {"BUILDKITE_PIPELINE_SLUG": None},
            ),
            (
                "non_canonical_pipeline_slug_on_opt_in_pr",
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-dev"},
            ),
            (
                "non_hex_commit_on_opt_in_pr",
                {"BUILDKITE_COMMIT": "HEAD"},
            ),
        )
        for name, overrides in skip_cases:
            with self.subTest(case=name):
                proc, calls = self._run(
                    manifest_rc=0,
                    extra_env={**pr_base_env, **overrides},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(_docker_calls(calls, "buildx"), [])

        with self.subTest(case="glob_label_does_not_expand_workspace_files"):

            def touch_label_file(repo_dir: pathlib.Path) -> dict[str, str]:
                (repo_dir / "run-ubench-eval").write_text("", encoding="utf-8")
                return {}

            proc, calls = self._run(
                manifest_rc=0,
                extra_env={
                    **pr_base_env,
                    "BUILDKITE_PULL_REQUEST_LABELS": "*,ready",
                },
                setup_repo=touch_label_file,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(_docker_calls(calls, "buildx"), [])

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

    def test_non_main_or_override_builds_skip_main_tags(self) -> None:
        custom_image = f"{_IMAGE_REPO}:prebuilt-image"
        main_env = {"BUILDKITE_BRANCH": "main", "BUILDKITE_COMMIT": _FULL_COMMIT}
        skip_cases = (
            ("pr_build_on_main", "dev", 1, {"BUILDKITE_PULL_REQUEST": "1234"}),
            ("merge_queue", "dev", 0, {"BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "main"}),
            ("non_main_branch", "dev", 0, {"BUILDKITE_BRANCH": "feat/topic"}),
            ("tag_build", "dev", 0, {"BUILDKITE_TAG": "v0.30.0"}),
            ("ci_image_override_dev", "dev", 0, {"CI_IMAGE": custom_image}),
            ("ci_image_override_prod", "prod", 0, {"CI_IMAGE": custom_image}),
            ("vllm_commit_override", "dev", 0, {"VLLM_COMMIT_HASH_OVERRIDE": "abc123"}),
            (
                "vllm_canary_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-canary-vllm"},
            ),
            ("vllm_canary_suite", "dev", 0, {"CI_SUITE": "vllm-canary"}),
            ("legacy_integration_suite", "dev", 0, {"CI_SUITE": "integration"}),
            (
                "dev_sandbox_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-dev"},
            ),
            (
                "legacy_torchtpu_nightly_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-torchtpu-nightly"},
            ),
            (
                "coverage_pipeline_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-coverage"},
            ),
            (
                "mq_canary_pipeline_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-ci-mq-canary"},
            ),
            (
                "unset_pipeline_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": None},
            ),
            (
                "empty_pipeline_slug",
                "dev",
                0,
                {"BUILDKITE_PIPELINE_SLUG": ""},
            ),
            ("legacy_torchtpu_nightly", "dev", 0, {"TORCHTPU_NIGHTLY": "1"}),
            ("unresolved_head_commit", "dev", 0, {"BUILDKITE_COMMIT": "HEAD"}),
            ("non_hex_commit_ref", "dev", 0, {"BUILDKITE_COMMIT": "main"}),
        )
        for name, target, manifest_rc, overrides in skip_cases:
            with self.subTest(case=name):
                proc, calls = self._run(
                    target=target,
                    manifest_rc=manifest_rc,
                    extra_env={**main_env, **overrides},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(_docker_calls(calls, "buildx"), [])
                if manifest_rc == 1:
                    self.assertEqual(
                        _build_labels(_docker_calls(calls, "build")[0]),
                        [f"{_REVISION_LABEL}={_FULL_COMMIT}"],
                    )
                if name == "ci_image_override_dev":
                    self.assertEqual(
                        _meta_sets(calls), [("CI_IMAGE_TAG", custom_image)]
                    )

        with self.subTest(case="wheel_canary_labels_base_without_main_tags"):
            proc, calls = self._run(
                meta_leg="torch-tpu",
                manifest_rc=1,
                pull_rc=1,
                extra_env={**main_env, "TORCH_TPU_VERSION_OVERRIDE": "0.2.0.dev9"},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(_docker_calls(calls, "buildx"), [])
            self.assertEqual(
                _build_labels(_docker_calls(calls, "build")[0]),
                [f"{_REVISION_LABEL}={_FULL_COMMIT}"],
            )


if __name__ == "__main__":
    unittest.main()
