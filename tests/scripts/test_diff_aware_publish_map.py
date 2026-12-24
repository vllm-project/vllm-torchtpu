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
"""Tests for the step that builds the diff-aware step -> code map in a Nightly:
bootstrap.py adding it after the steps that record, and publish_map.sh, which
it runs (with stub buildkite-agent, gcloud and git)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import yaml  # pyrefly: ignore[missing-import]

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO_ROOT / ".buildkite/scripts"
sys.path.insert(0, str(_SCRIPTS))
bootstrap = importlib.import_module("bootstrap")
_PUBLISH = _SCRIPTS / "diff_aware/publish_map.sh"
_POD_ROOT = "/workspace/vllm-torchtpu/src/vllm_torchtpu/"
# One process file as fnrec.py writes it (tab-separated), with a clean exit.
_RECORDING = (
    "\t".join(["#start", "pid=7", f"root={_POD_ROOT}", "BUILDKITE_PARALLEL_JOB_COUNT="])
    + f"\n#root\t{_POD_ROOT}\tt=1\n{_POD_ROOT}a.py\tf\t10\n"
    + "#end\troot=1\tother=0\tlines=0\terrors=0\tlast_error=\tt=2\n"
)

# Two lanes of a Nightly, cut down to what the map step depends on: steps that
# record (with and without an `if`), a group, and a parallel step.
_LANES = {
    "tests": """\
steps:
  - group: "Unit Tests on TPU"
    steps:
      - label: "General (Nightly)"
        key: "unit_tests_general_nightly"
        if: 'build.env("NIGHTLY") == "1"'
        parallelism: 2
        commands:
          - echo tests
      - label: "General (PR)"
        key: "unit_tests_general_pr"
        if: 'build.env("NIGHTLY") != "1"'
        commands:
          - echo tests
""",
    "integration": """\
steps:
  - group: "Integration Tests on TPU"
    key: "integration_tpu"
    steps:
      - label: "Integration: apc"
        key: "integration_apc"
        commands:
          - echo integration
""",
}


class MapStepUploadTest(unittest.TestCase):
    """bootstrap.upload_stages adds the map step after the steps that record."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = pathlib.Path(tmp.name)
        (self.repo / ".buildkite").mkdir()
        for lane, text in _LANES.items():
            (self.repo / f".buildkite/pipeline_{lane}.yml").write_text(text)
        self.meta: set[str] = set()
        self.uploads: list[dict[str, Any]] = []
        self.fail_map_upload = False

    def _agent(
        self, *args: str, input_text: str | None = None, **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        ok = subprocess.CompletedProcess(list(args), 0, "", "")
        if args[:2] == ("meta-data", "exists"):
            return subprocess.CompletedProcess(
                list(args), 0 if args[2] in self.meta else 100, "", ""
            )
        if args[:2] == ("meta-data", "set"):
            self.meta.add(args[2])
            return ok
        if args[:2] == ("pipeline", "upload") and "--dry-run" in args:
            doc = yaml.safe_load(input_text or "") or {}
            return subprocess.CompletedProcess(list(args), 0, json.dumps(doc), "")
        if args[:2] == ("pipeline", "upload"):
            payload = json.loads(input_text or "{}")
            if self.fail_map_upload and "--no-interpolation" not in args:
                raise subprocess.CalledProcessError(1, list(args))
            self.uploads.append(payload)
        return ok

    def _upload(self, record_lanes: frozenset[str]) -> int:
        # bootstrap prints its progress; keep it out of the test output.
        with (
            mock.patch.object(bootstrap, "_agent", self._agent),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return bootstrap.upload_stages(
                (("tests", "integration"),),
                {"NIGHTLY": "1"},
                repo_root=self.repo,
                record_lanes=record_lanes,
            )

    def _map_steps(self) -> list[dict[str, Any]]:
        return [
            step
            for payload in self.uploads
            for step in payload.get("steps") or []
            if isinstance(step, dict) and step.get("key") == "diff_aware_map"
        ]

    def test_waits_on_every_step_that_records_whatever_its_outcome(self) -> None:
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        (step,) = self._map_steps()
        self.assertEqual(
            step["depends_on"],
            [
                "v7x_integration_apc",
                "v7x_unit_tests_general_nightly",
                "v7x_unit_tests_general_pr",
            ],
        )
        self.assertTrue(step["allow_dependency_failure"])
        self.assertTrue(step["soft_fail"])
        self.assertEqual(
            step["env"], {"DIFF_AWARE_MAP_GCS_DIR": bootstrap.DIFF_AWARE_MAP_GCS_DIR}
        )
        self.assertEqual(
            step["command"], "bash .buildkite/scripts/diff_aware/publish_map.sh"
        )
        self.assertTrue((_REPO_ROOT / step["command"].split()[-1]).is_file())

    def test_only_the_lanes_that_record_are_waited_on(self) -> None:
        self._upload(frozenset({"integration"}))
        (step,) = self._map_steps()
        self.assertEqual(step["depends_on"], ["v7x_integration_apc"])

    def test_no_map_step_when_nothing_records(self) -> None:
        self._upload(frozenset())
        self.assertEqual(self._map_steps(), [])
        self.assertEqual(len(self.uploads), 2)

    def test_a_retried_uploader_does_not_add_it_twice(self) -> None:
        self._upload(frozenset({"tests", "integration"}))
        self.meta = {k for k in self.meta if "diff_aware_map" in k}
        self.uploads.clear()
        self._upload(frozenset({"tests", "integration"}))
        self.assertEqual(self._map_steps(), [])

    def test_a_failed_map_upload_only_warns(self) -> None:
        self.fail_map_upload = True
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        self.assertEqual(self._map_steps(), [])
        self.assertFalse(any("diff_aware_map" in k for k in self.meta))


class PublishMapTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.log = self.tmp / "calls.log"
        # A checkout holding the scripts publish_map.sh runs, where it runs.
        self.work = self.tmp / "work"
        scripts = self.work / ".buildkite/scripts"
        (scripts / "diff_aware").mkdir(parents=True)
        for name in ("tpu_generations.py", "diff_aware/build_map.py"):
            (scripts / name).write_text((_SCRIPTS / name).read_text())
        (self.work / "src/vllm_torchtpu").mkdir(parents=True)
        recording = self.tmp / "recording.txt"
        recording.write_text(_RECORDING)
        # buildkite-agent: `artifact download` lays one recording out under
        # the destination; `step get outcome` says passed; uploads succeed.
        self._stub(
            "buildkite-agent",
            f'echo "buildkite-agent $*" >> "{self.log}"\n'
            'if [ "$1 $2" = "artifact download" ]; then\n'
            '  d="$4/diff_aware_recordings/fnrec/v7x_integration_a/0"\n'
            '  mkdir -p "$d"\n'
            f'  cp "{recording}" "$d/fn.h.n.1.txt"\n'
            "fi\n"
            '[ "$1 $2" = "step get" ] && echo passed\n'
            "exit 0",
        )
        self._stub("git", 'echo "0123abcd"')

    def _stub(self, name: str, body: str) -> None:
        stub = self.bin / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)

    def _run(self, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(_PUBLISH)],
            cwd=self.work,
            env={"PATH": os.pathsep.join([str(self.bin), "/usr/bin", "/bin"]), **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def _calls(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def test_uploads_the_map_and_publishes_commit_then_latest(self) -> None:
        self._stub("gcloud", f'echo "gcloud $*" >> "{self.log}"')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps/")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self._calls().splitlines()
        self.assertIn("buildkite-agent artifact upload diff_aware_map.json", calls)
        gcloud = [c for c in calls if c.startswith("gcloud")]
        self.assertEqual(
            gcloud,
            [
                "gcloud storage cp diff_aware_map.json gs://bucket/maps/0123abcd.json",
                "gcloud storage cp diff_aware_map.json gs://bucket/maps/latest.json",
            ],
        )
        step_map = json.loads((self.work / "diff_aware_map.json").read_text())
        self.assertEqual(step_map["commit"], "0123abcd")
        self.assertTrue(step_map["generations"]["v7x"]["integration_a"]["healthy"])

    def test_without_a_gcs_dir_only_the_artifact_goes_up(self) -> None:
        self._stub("gcloud", f'echo "gcloud $*" >> "{self.log}"')
        proc = self._run()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("gcloud", self._calls())

    def test_a_failed_gcs_copy_fails_the_step_and_keeps_latest(self) -> None:
        self._stub("gcloud", f'echo "gcloud $*" >> "{self.log}"\nexit 1')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not publish the map", proc.stderr)
        self.assertNotIn("latest.json", self._calls())


if __name__ == "__main__":
    unittest.main()
