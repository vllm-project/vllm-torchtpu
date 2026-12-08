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
"""Tests for .buildkite/scripts/build_candidate_images.sh, with docker,
buildkite-agent and timeout stubbed (docker/build_image.sh runs for real and
hands its `docker build` to the stub)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from command_stubs import (  # noqa: E402
    agent_calls,
    docker_calls,
    meta_sets,
    read_calls,
    write_stub,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / ".buildkite" / "scripts" / "build_candidate_images.sh"
_GAR = "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu"
# The checkout's own commit: the script resolves it from git, since
# BUILDKITE_COMMIT reads "HEAD" on a scheduled or hand-started build.
_COMMIT = subprocess.run(
    ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()

# `docker inspect` of a pushed image prints its digest reference; `docker run`
# (the prod smoke check) fails when TEST_SMOKE_FAIL is set.
_DOCKER = """
import hashlib
if args[:1] == ["inspect"]:
    image = args[-1]
    repo = image.rsplit(":", 1)[0]
    print(f"{repo}@sha256:" + hashlib.sha256(repo.encode()).hexdigest())
elif args[:1] == ["run"] and os.environ.get("TEST_SMOKE_FAIL"):
    sys.exit(1)
"""

_TIMEOUT = """
import subprocess
sys.exit(subprocess.call(args[1:]))
"""


def _ref(target: str) -> str:
    import hashlib

    repo = f"{_GAR}/vllm-torchtpu-{target}"
    return f"{repo}@sha256:" + hashlib.sha256(repo.encode()).hexdigest()


class TestBuildCandidateImages(unittest.TestCase):
    def _run(self, **env: str):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            write_stub(bin_dir, "docker", _DOCKER)
            write_stub(bin_dir, "buildkite-agent", "")
            write_stub(bin_dir, "timeout", _TIMEOUT)
            log = tmp_path / "calls.jsonl"
            proc = subprocess.run(
                ["bash", str(_SCRIPT)],
                cwd=_REPO_ROOT,
                env={
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "HOME": str(tmp_path),
                    "TEST_CALL_LOG": str(log),
                    "TEST_LOG_ENV": (
                        "CANDIDATE_DEV_IMAGE,NIGHTLY_OWNS_REPORT,NIGHTLY_COMMIT"
                    ),
                    "BUILDKITE_COMMIT": "HEAD",
                    "BUILDKITE_BRANCH": "main",
                    "BUILDKITE_BUILD_NUMBER": "7",
                    **env,
                },
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, read_calls(log)

    def test_builds_pushes_and_uploads_the_qualify_steps(self) -> None:
        for source, owns in (("schedule", "1"), ("ui", "0"), ("api", "0")):
            with self.subTest(source=source):
                proc, calls = self._run(BUILDKITE_SOURCE=source)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                pushed = [args[1] for args in docker_calls(calls, "push")]
                self.assertEqual(len(pushed), 3)
                for image, target in zip(pushed, ("ci", "dev", "prod")):
                    self.assertTrue(
                        image.startswith(f"{_GAR}/vllm-torchtpu-{target}:candidate-")
                    )
                    self.assertIn(_COMMIT[:12], image)
                metas = dict(meta_sets(calls))
                for target in ("ci", "dev", "prod"):
                    self.assertEqual(metas[f"nightly-candidate-{target}"], _ref(target))
                self.assertEqual(metas["nightly-commit"], _COMMIT)
                self.assertIn("nightly-date", metas)
                self.assertIn("nightly-vllm-ref", metas)
                [upload] = agent_calls(calls, "pipeline", "upload")
                self.assertTrue(
                    upload["args"][2].endswith("pipeline_nightly_qualify.yml")
                )
                # Only the scheduled nightly owns the nightly report.
                self.assertEqual(
                    upload["env"],
                    {
                        "CANDIDATE_DEV_IMAGE": _ref("dev"),
                        "NIGHTLY_OWNS_REPORT": owns,
                        "NIGHTLY_COMMIT": _COMMIT,
                    },
                )

    def test_every_image_is_labeled_with_the_commit(self) -> None:
        proc, calls = self._run(BUILDKITE_SOURCE="schedule")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        builds = docker_calls(calls, "build")
        self.assertEqual(len(builds), 3)
        for build in builds:
            self.assertIn(f"org.opencontainers.image.revision={_COMMIT}", build)

    def test_other_branches_fail_before_building(self) -> None:
        for branch in ("releases/v0.32.0", "feature"):
            with self.subTest(branch=branch):
                proc, calls = self._run(BUILDKITE_BRANCH=branch)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("qualifies main only", proc.stderr)
                self.assertEqual(docker_calls(calls, "build"), [])
                self.assertEqual(agent_calls(calls, "pipeline", "upload"), [])

    def test_failed_prod_smoke_check_pushes_no_prod(self) -> None:
        proc, calls = self._run(BUILDKITE_SOURCE="schedule", TEST_SMOKE_FAIL="1")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("smoke check", proc.stderr)
        pushed = [args[1] for args in docker_calls(calls, "push")]
        self.assertFalse(any("vllm-torchtpu-prod" in image for image in pushed))
        self.assertEqual(agent_calls(calls, "pipeline", "upload"), [])


if __name__ == "__main__":
    unittest.main()
