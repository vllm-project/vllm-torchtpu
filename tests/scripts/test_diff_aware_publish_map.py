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
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import yaml  # pyrefly: ignore[missing-import]

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO_ROOT / ".buildkite/scripts"
# The modules importing bootstrap adds to sys.modules.
_BOOTSTRAP_MODULES = (
    "bootstrap",
    "cap_pr_tpu_concurrency",
    "select_pr_tests",
    "tpu_generations",
)
_MAP_META = "upload-stages:upload_stage_0:diff_aware_map"
# What the map step waits on for _LANES in a Nightly: every step that records
# and runs, so not the (PR) step, whose `if` is '"1" != "1"' there.
_WAITS_ON = ["v7x_integration_apc", "v7x_unit_tests_general_nightly"]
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

    bp: Any

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        saved = {name: sys.modules.get(name) for name in _BOOTSTRAP_MODULES}

        def restore() -> None:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        cls.addClassCleanup(restore)
        with mock.patch.object(sys, "path", [str(_SCRIPTS), *sys.path]):
            cls.bp = importlib.import_module("bootstrap")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = pathlib.Path(tmp.name)
        (self.repo / ".buildkite").mkdir()
        for lane, text in _LANES.items():
            (self.repo / f".buildkite/pipeline_{lane}.yml").write_text(text)
        # Build meta-data: key -> value.
        self.meta: dict[str, str] = {}
        self.uploads: list[dict[str, Any]] = []
        self.fail_map_upload = False
        self.fail_map_meta = False
        self.fail_recorded_meta = False

    def _agent(
        self, *args: str, input_text: str | None = None, **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        ok = subprocess.CompletedProcess(list(args), 0, "", "")
        if args[:2] == ("meta-data", "exists"):
            return subprocess.CompletedProcess(
                list(args), 0 if args[2] in self.meta else 100, "", ""
            )
        if args[:2] == ("meta-data", "get"):
            if args[2] not in self.meta:
                return subprocess.CompletedProcess(list(args), 100, "", "")
            return subprocess.CompletedProcess(list(args), 0, self.meta[args[2]], "")
        if args[:2] == ("meta-data", "set"):
            if self.fail_map_meta and "diff_aware_map" in args[2]:
                raise subprocess.CalledProcessError(1, list(args))
            if self.fail_recorded_meta and ":recorded:" in args[2]:
                raise subprocess.CalledProcessError(1, list(args))
            self.meta[args[2]] = args[3]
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

    def _upload(
        self, record_lanes: frozenset[str], env: dict[str, str] | None = None
    ) -> int:
        # bootstrap prints its progress; keep it out of the test output.
        self.stderr = io.StringIO()
        with (
            mock.patch.object(self.bp, "_agent", self._agent),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(self.stderr),
        ):
            return self.bp.upload_stages(
                (("tests", "integration"),),
                {"NIGHTLY": "1"} if env is None else env,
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
        self.assertEqual(step["depends_on"], _WAITS_ON)
        self.assertTrue(step["allow_dependency_failure"])
        self.assertTrue(step["soft_fail"])
        # One at a time across builds, so two never race on latest.json.
        self.assertEqual(step["concurrency"], 1)
        self.assertEqual(step["concurrency_group"], "vllm-torchtpu-diff-aware-map")
        self.assertEqual(step["concurrency_method"], "eager")
        self.assertEqual(
            step["env"], {"DIFF_AWARE_MAP_GCS_DIR": self.bp.DIFF_AWARE_MAP_GCS_DIR}
        )
        self.assertEqual(
            step["command"],
            "timeout --kill-after=1m 25m bash "
            ".buildkite/scripts/diff_aware/publish_map.sh",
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

    def test_no_map_step_in_a_build_without_nightly(self) -> None:
        # Its `if`s keep build.env("NIGHTLY"), so which steps Buildkite drops
        # is not known here; the steps still record.
        self._upload(frozenset({"tests", "integration"}), env={})
        self.assertEqual(self._map_steps(), [])
        self.assertEqual(len(self.uploads), 2)

    def test_a_retried_uploader_does_not_add_it_twice(self) -> None:
        self._upload(frozenset({"tests", "integration"}))
        self.meta = {k: v for k, v in self.meta.items() if "diff_aware_map" in k}
        self.uploads.clear()
        self._upload(frozenset({"tests", "integration"}))
        self.assertEqual(self._map_steps(), [])

    def test_a_retry_after_every_lane_went_up_waits_on_all_of_them(self) -> None:
        # The first attempt sent both lanes up and died before the map step.
        self._upload(frozenset({"tests", "integration"}))
        del self.meta[_MAP_META]
        self.uploads.clear()
        self._upload(frozenset({"tests", "integration"}))
        (step,) = self._map_steps()
        self.assertEqual(step["depends_on"], _WAITS_ON)
        # Only the map step went up: both lanes were skipped.
        self.assertEqual(len(self.uploads), 1)

    def test_a_retry_after_one_of_two_lanes_waits_on_both(self) -> None:
        # Lanes go up in reverse, so the first attempt died after integration.
        self._upload(frozenset({"tests", "integration"}))
        self.meta = {
            k: v for k, v in self.meta.items() if ":tests:" not in k and k != _MAP_META
        }
        self.uploads.clear()
        self._upload(frozenset({"tests", "integration"}))
        (step,) = self._map_steps()
        self.assertEqual(step["depends_on"], _WAITS_ON)

    def test_a_retry_that_cannot_read_earlier_keys_adds_no_map_step(self) -> None:
        # The stored keys don't parse, or are missing: the first attempt could
        # not store them and died before its map step.
        for stored in ("not json", None):
            with self.subTest(stored=stored):
                self.meta.clear()
                self.uploads.clear()
                self._upload(frozenset({"tests", "integration"}))
                del self.meta[_MAP_META]
                (recorded,) = [k for k in self.meta if ":recorded:integration" in k]
                if stored is None:
                    del self.meta[recorded]
                else:
                    self.meta[recorded] = stored
                self.uploads.clear()
                self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
                self.assertEqual(self._map_steps(), [])
                self.assertIn("this build publishes no map", self.stderr.getvalue())

    def test_a_failed_map_upload_only_warns(self) -> None:
        self.fail_map_upload = True
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        self.assertEqual(self._map_steps(), [])
        self.assertFalse(any("diff_aware_map" in k for k in self.meta))
        self.assertIn(
            "could not upload the diff-aware map step", self.stderr.getvalue()
        )

    def test_failing_to_record_the_upload_only_warns(self) -> None:
        self.fail_map_meta = True
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        self.assertEqual(len(self._map_steps()), 1)
        self.assertIn(
            "uploaded the diff-aware map step but could not record",
            self.stderr.getvalue(),
        )

    def test_failing_to_store_the_recorded_keys_only_warns(self) -> None:
        # This attempt still knows the keys, so its map step waits on all.
        self.fail_recorded_meta = True
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        (step,) = self._map_steps()
        self.assertEqual(len(step["depends_on"]), len(_WAITS_ON))
        self.assertIn("could not record integration:v7x's", self.stderr.getvalue())
        # Both lanes are still marked uploaded, so a retry never sends them twice.
        self.assertIn("upload-stages:upload_stage_0:tests:v7x", self.meta)
        self.assertIn("upload-stages:upload_stage_0:integration:v7x", self.meta)
        # A retry after this attempt died before its map step cannot tell what
        # the skipped lanes record, so it adds no map step.
        del self.meta[_MAP_META]
        self.fail_recorded_meta = False
        self.uploads.clear()
        self.assertEqual(self._upload(frozenset({"tests", "integration"})), 0)
        self.assertEqual(self._map_steps(), [])

    def test_a_plainly_false_if_is_told_apart_from_one_that_may_hold(self) -> None:
        false = ['"1" != "1"', '"1" != "1" && "1" == "1"', '"v6e" == "v7x"']
        maybe = [
            None,
            '"1" == "1"',
            '"1" == "1" && "v7x" == "v7x"',
            'build.env("NIGHTLY") != "1"',
            '"${TPU_GENERATION:-v7x}" == "v7x"',
            '"1" != "1" || build.branch == "main"',
            # True as a whole: without the "(" guard its middle term would
            # wrongly make it read as plainly false.
            '!(build.branch == "x" && "1" != "1" && build.branch == "y")',
        ]
        for condition in false:
            self.assertTrue(self.bp._if_is_false(condition), condition)
        for condition in maybe:
            self.assertFalse(self.bp._if_is_false(condition), condition)

    def test_a_lost_agent_retries_the_map_step_and_a_timeout_does_not(self) -> None:
        self._upload(frozenset({"integration"}))
        (step,) = self._map_steps()
        # A timed-out or cancelled job also ends with exit -1, but with
        # signal_reason cancel; that rule comes first, so it never retries.
        self.assertEqual(
            step["retry"],
            {
                "automatic": [
                    {"exit_status": -1, "signal_reason": "cancel", "limit": 0},
                    {"exit_status": -1, "limit": 2},
                ]
            },
        )

    def test_the_script_ends_before_the_step_times_out(self) -> None:
        # A hung run ends with timeout's own exit status, a normal failure
        # soft_fail covers, well before Buildkite's timeout_in_minutes.
        self._upload(frozenset({"integration"}))
        (step,) = self._map_steps()
        limit = re.fullmatch(
            r"timeout --kill-after=1m (\d+)m bash \S+", step["command"]
        )
        self.assertIsNotNone(limit, step["command"])
        assert limit is not None
        self.assertLess(int(limit[1]) + 1, step["timeout_in_minutes"])

    def test_every_if_on_a_recording_step_is_one_if_is_false_can_decide(
        self,
    ) -> None:
        # The map step must not wait on a step Buildkite drops, so every `if`
        # on a step that records has to be one _if_is_false can evaluate in a
        # Nightly: build.env("NIGHTLY") substituted (prepare_upload_yaml) and
        # ${VAR:-default} interpolated by the upload, leaving only &&-joined
        # comparisons of two string literals. A new form (build.branch ==
        # "main", ||, parentheses) fails here instead of in a Nightly. Every
        # step that records also needs a key: the map step waits on recorded
        # steps by key (_recorded_keys), so one without a key would record
        # but never be waited on.
        def decidable(condition: str) -> bool:
            text = condition.replace('build.env("NIGHTLY")', '"1"')
            text = re.sub(r"\$\{[A-Za-z0-9_]+(?::-([^}]*))?\}", r"\1", text)
            return (
                "||" not in text
                and "(" not in text
                and all(
                    self.bp._LITERAL_COMPARISON_RE.fullmatch(term.strip())
                    for term in text.split("&&")
                )
            )

        def conditions(steps: list[Any]) -> list[str]:
            found = []
            for step in steps:
                if isinstance(step, dict):
                    if step.get("if") is not None:
                        found.append(step["if"])
                    found += conditions(step.get("steps") or [])
            return found

        self.assertFalse(decidable('build.branch == "main"'))
        self.assertFalse(decidable('"1" == "1" || "a" == "b"'))
        checked = keyed = 0
        for lane in sorted(self.bp.DIFF_AWARE_RECORD_LANES):
            path = _REPO_ROOT / f".buildkite/pipeline_{lane}.yml"
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            for condition in conditions(doc["steps"]):
                checked += 1
                self.assertTrue(decidable(condition), f"{path.name}: {condition}")
            # The steps _add_record_env turns recording on for, found the way
            # it finds them.
            for step in self.bp.tpu_generations.own_steps(doc["steps"]):
                if not {"command", "commands", "plugins"} & step.keys():
                    continue
                keyed += 1
                key = step.get("key")
                self.assertTrue(
                    isinstance(key, str) and key.strip(),
                    f"{path.name}: {step.get('label')} has no key",
                )
        self.assertGreater(checked, 0)
        self.assertGreater(keyed, 0)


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
        (self.work / ".buildkite/pipeline_tests.yml").write_text(
            (_REPO_ROOT / ".buildkite/pipeline_tests.yml").read_text()
        )
        (self.work / "src/vllm_torchtpu").mkdir(parents=True)
        recording = self.tmp / "recording.txt"
        recording.write_text(_RECORDING)
        # buildkite-agent: `artifact download` lays one recording and its
        # manifest out under the destination; `step get outcome` says passed;
        # uploads succeed.
        self._stub(
            "buildkite-agent",
            f'echo "buildkite-agent $*" >> "{self.log}"\n'
            'if [ "$1 $2" = "artifact download" ]; then\n'
            '  d="$4/diff_aware_recordings/fnrec/v7x_integration_a/0"\n'
            '  mkdir -p "$d"\n'
            f'  cp "{recording}" "$d/fn.h.n.1.txt"\n'
            # The manifest record_env.sh writes before each upload.
            "  printf 'fn.h.n.1.txt\\n' > \"$d/manifest.0.h.1.txt\"\n"
            "fi\n"
            '[ "$1 $2" = "step get" ] && echo passed\n'
            "exit 0",
        )
        # git: this build is at 0123abcd, which older111 is an ancestor of and
        # which is itself an ancestor of newer999; it is on main.
        self._git()
        # python3 is the interpreter running these tests, whatever the PATH.
        self._stub("python3", f'exec "{sys.executable}" "$@"')
        # timeout (not on every Mac): log the limit and the command, then run it.
        self._stub("timeout", f'echo "timeout $1 $2" >> "{self.log}"\nshift\nexec "$@"')

    def _git(
        self, on_main: bool = True, fetches: bool = True, shallow: bool = False
    ) -> None:
        """Stub git: 0123abcd is on main (FETCH_HEAD) or not, fetching main
        works or fails, and the checkout is shallow or not."""
        self._stub(
            "git",
            f'echo "git $*" >> "{self.log}"\n'
            'case "$*" in\n'
            '  "rev-parse HEAD") echo 0123abcd ;;\n'
            '  "rev-parse --is-shallow-repository") '
            f"echo {str(shallow).lower()} ;;\n"
            f'  "fetch --quiet origin main") exit {0 if fetches else 1} ;;\n'
            '  "merge-base --is-ancestor 0123abcd FETCH_HEAD") '
            f"exit {0 if on_main else 1} ;;\n"
            '  "merge-base --is-ancestor older111 0123abcd") exit 0 ;;\n'
            '  "merge-base --is-ancestor 0123abcd newer999") exit 0 ;;\n'
            '  "merge-base --is-ancestor"*) exit 1 ;;\n'
            "esac\n"
            "exit 0",
        )

    def _gcloud(self, latest: str = "missing", copies_work: bool = True) -> None:
        """Stub gcloud. `storage cat` of latest.json answers as GCS does for a
        missing object ("missing"), fails some other way ("error", or
        "error-not-found", whose message has "not found" and "404" in it but
        is no missing object), or prints `latest`; `storage cp` succeeds or
        fails."""
        if latest == "missing":
            cat = (
                'echo "ERROR: (gcloud.storage.cat) The following URLs matched '
                'no objects or files:" >&2; exit 1'
            )
        elif latest == "error":
            cat = 'echo "ERROR: HTTPError 403: permission denied" >&2; exit 1'
        elif latest == "error-not-found":
            cat = 'echo "ERROR: credentials not found (request id 404f1e)" >&2; exit 1'
        else:
            cat = f"echo '{latest}'; exit 0"
        self._stub(
            "gcloud",
            f'echo "gcloud $*" >> "{self.log}"\n'
            f'if [ "$1 $2" = "storage cat" ]; then {cat}; fi\n'
            f"exit {0 if copies_work else 1}",
        )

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

    def _artifact_went_up(self) -> bool:
        upload = "buildkite-agent artifact upload diff_aware_map.json"
        return upload in self._calls().splitlines()

    def _copies(self) -> list[str]:
        return [
            c for c in self._calls().splitlines() if c.startswith("gcloud storage cp")
        ]

    _BOTH = [
        "gcloud storage cp diff_aware_map.json gs://bucket/maps/0123abcd.json",
        "gcloud storage cp diff_aware_map.json gs://bucket/maps/latest.json",
    ]

    def test_uploads_the_map_and_publishes_commit_then_latest(self) -> None:
        self._gcloud()
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps/")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self._artifact_went_up())
        self.assertEqual(self._copies(), self._BOTH)
        step_map = json.loads((self.work / "diff_aware_map.json").read_text())
        # Every gcloud call and publish_map.sh's own git fetch have a time limit
        # (commit_order's fetch, in release/lib.sh, does not).
        limited = [c for c in self._calls().splitlines() if c.startswith("timeout")]
        self.assertEqual(
            limited,
            [
                "timeout 300 gcloud",
                "timeout 300 git",
                "timeout 300 gcloud",
                "timeout 300 gcloud",
            ],
        )
        self.assertEqual(step_map["commit"], "0123abcd")
        self.assertTrue(step_map["generations"]["v7x"]["integration_a"]["healthy"])

    def test_latest_moves_forward_from_an_older_commit(self) -> None:
        self._gcloud(latest='{"commit": "older111"}')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self._copies(), self._BOTH)

    def test_a_retried_build_of_the_same_commit_rewrites_latest(self) -> None:
        self._gcloud(latest='{"commit": "0123abcd"}')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self._copies(), self._BOTH)

    def test_latest_never_moves_back_to_an_older_commit(self) -> None:
        # latest.json names newer999, which this build's commit is an
        # ancestor of (a retried old Nightly).
        self._gcloud(latest='{"commit": "newer999"}')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Not moving latest.json", proc.stdout)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_a_latest_json_it_cannot_read_fails_without_moving_it(self) -> None:
        self._gcloud(latest="error")
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not read gs://bucket/maps/latest.json", proc.stderr)
        self.assertIn("permission denied", proc.stderr)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_a_latest_json_naming_no_commit_fails_without_moving_it(self) -> None:
        self._gcloud(latest="{}")
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("latest.json names no commit", proc.stderr)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_a_read_error_that_only_looks_like_not_found_fails(self) -> None:
        self._gcloud(latest="error-not-found")
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not read gs://bucket/maps/latest.json", proc.stderr)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_a_latest_commit_it_cannot_order_fails_without_moving_it(self) -> None:
        # latest.json names a commit on another history than this build's.
        self._gcloud(latest='{"commit": "diverged"}')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not order 0123abcd", proc.stderr)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_a_commit_not_on_main_never_moves_latest(self) -> None:
        # A build made by hand with branch main and a commit that never landed.
        self._git(on_main=False)
        self._gcloud(latest='{"commit": "older111"}')
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("0123abcd is not on main", proc.stdout)
        self.assertEqual(self._copies(), self._BOTH[:1])
        self.assertNotIn("gcloud storage cat", self._calls())

    def test_a_shallow_checkout_is_made_whole_before_the_main_check(self) -> None:
        self._git(shallow=True)
        self._gcloud()
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        git = [c for c in self._calls().splitlines() if c.startswith("git fetch")]
        self.assertEqual(
            git[:2],
            ["git fetch --quiet --unshallow origin", "git fetch --quiet origin main"],
        )
        self.assertIn("timeout 900 git", self._calls())
        self.assertEqual(self._copies(), self._BOTH)

    def test_failing_to_fetch_main_fails_without_moving_latest(self) -> None:
        self._git(fetches=False)
        self._gcloud()
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not fetch main", proc.stderr)
        self.assertEqual(self._copies(), self._BOTH[:1])

    def test_without_a_gcs_dir_only_the_artifact_goes_up(self) -> None:
        self._gcloud()
        proc = self._run()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self._artifact_went_up())
        self.assertNotIn("gcloud", self._calls())

    def test_a_failed_gcs_copy_fails_the_step_and_keeps_latest(self) -> None:
        self._gcloud(copies_work=False)
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("could not publish the map", proc.stderr)
        self.assertTrue(self._artifact_went_up())
        self.assertNotIn("latest.json", self._calls())

    def test_a_checkout_without_pipeline_tests_fails_the_step(self) -> None:
        self._gcloud()
        (self.work / ".buildkite/pipeline_tests.yml").unlink()
        proc = self._run(DIFF_AWARE_MAP_GCS_DIR="gs://bucket/maps")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("pipeline_tests.yml", proc.stderr)
        self.assertNotIn("gcloud", self._calls())


if __name__ == "__main__":
    unittest.main()
