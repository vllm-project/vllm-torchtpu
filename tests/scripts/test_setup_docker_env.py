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
"""

_DOCKER_BODY = """
# Simulate cleanup_docker.sh / manifest inspect / pull / build / push / rmi.
if args[:1] == ["manifest"]:
    sys.exit({manifest_rc})
if args[:1] == ["pull"]:
    sys.exit({pull_rc})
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
        extra_env: dict[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]]]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            repo_dir = tmp_path / "repo"
            for relative in _COPIED_FILES:
                dest = repo_dir / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(_REPO_ROOT / relative, dest)

            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            _write_stub(
                bin_dir, "buildkite-agent", _AGENT_BODY.format(meta_leg=meta_leg)
            )
            _write_stub(
                bin_dir,
                "docker",
                _DOCKER_BODY.format(manifest_rc=manifest_rc, pull_rc=pull_rc),
            )
            _write_stub(bin_dir, "curl", _CURL_BODY)

            log_path = tmp_path / "calls.jsonl"
            env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": str(tmp_path),
                "TEST_CALL_LOG": str(log_path),
                "BUILDKITE_COMMIT": "deadbeef",
                "ACCESS_TOKEN": "fake-token",
                **(extra_env or {}),
            }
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
                builds = _docker_calls(calls, "build")
                self.assertEqual(len(builds), 1)
                self.assertEqual("--no-cache" in builds[0], expect_no_cache)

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
                self.assertNotIn("--no-cache", builds[1])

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
                pushes = _docker_calls(calls, "push")
                if expect_rebuild:
                    self.assertEqual(len(builds), 1)
                    self.assertIn("--no-cache", builds[0])
                    self.assertEqual(len(pushes), 1)
                else:
                    self.assertEqual(builds, [])
                    self.assertEqual(pushes, [])


if __name__ == "__main__":
    unittest.main()
