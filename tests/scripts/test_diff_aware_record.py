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
"""Tests for the diff-aware function recorder and its CI wiring.

`.buildkite/scripts/diff_aware/` holds the recorder (fnrec.py, adapted from
vllm-project/ci-infra) and record_env.sh, which run.sh's pod program sources
when CI_DIFF_AWARE_RECORD=1.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_RECORDER_DIR = _REPO_ROOT / ".buildkite/scripts/diff_aware"
_RECORD_ENV = ".buildkite/scripts/diff_aware/record_env.sh"


def _source_record_env(
    env: dict[str, str], cwd: pathlib.Path
) -> subprocess.CompletedProcess:
    """Source record_env.sh in a fresh bash and print what it exported."""
    script = (
        f". {_REPO_ROOT / _RECORD_ENV}\n"
        'echo "OUT=${FNREC_OUT:-}"\n'
        'echo "ROOT=${FNREC_ROOT:-}"\n'
        'echo "PKG=${FNREC_PACKAGE:-}"\n'
        'echo "ARTIFACTS=${ARTIFACTS_DIR:-}"\n'
    )
    return subprocess.run(
        ["bash", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _exports(proc: subprocess.CompletedProcess) -> dict[str, str]:
    return dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)


class RecordEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        # A stub python3 stands in for install.py, so the test never writes
        # into this interpreter's site-packages.
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.base_env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"}

    def _stub_python(self, body: str) -> None:
        stub = self.bin / "python3"
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)

    def test_off_unless_switch_is_1(self) -> None:
        self._stub_python("echo should-not-run; exit 1")
        for value in (None, "", "0", "true"):
            env = dict(self.base_env)
            if value is not None:
                env["CI_DIFF_AWARE_RECORD"] = value
            got = _exports(_source_record_env(env, self.tmp))
            self.assertEqual(got["OUT"], "", value)
            self.assertEqual(got["ROOT"], "", value)
            self.assertEqual(got["ARTIFACTS"], "", value)

    def test_on_arms_the_recorder_under_artifacts_dir(self) -> None:
        self._stub_python("echo /fake/vllm_torchtpu")
        env = {
            **self.base_env,
            "CI_DIFF_AWARE_RECORD": "1",
            "ARTIFACTS_DIR": "artifacts",
            "BUILDKITE_STEP_KEY": "unit_tests_general_pr",
            "BUILDKITE_PARALLEL_JOB": "2",
        }
        got = _exports(_source_record_env(env, self.tmp))
        expected = self.tmp.resolve() / "artifacts/fnrec/unit_tests_general_pr/2"
        self.assertEqual(pathlib.Path(got["OUT"]).resolve(), expected)
        self.assertTrue(expected.is_dir())
        self.assertEqual(got["ROOT"], "/fake/vllm_torchtpu")
        self.assertEqual(got["PKG"], "vllm_torchtpu")

    def test_on_without_artifacts_dir_sets_one_so_it_is_uploaded(self) -> None:
        self._stub_python("echo /fake/vllm_torchtpu")
        env = {**self.base_env, "CI_DIFF_AWARE_RECORD": "1"}
        got = _exports(_source_record_env(env, self.tmp))
        self.assertEqual(got["ARTIFACTS"], "diff_aware_artifacts")
        self.assertTrue((self.tmp / "diff_aware_artifacts/fnrec/step/0").is_dir())

    def test_failed_install_warns_and_leaves_the_recorder_off(self) -> None:
        self._stub_python("exit 1")
        env = {**self.base_env, "CI_DIFF_AWARE_RECORD": "1"}
        proc = _source_record_env(env, self.tmp)
        got = _exports(proc)
        self.assertEqual(got["OUT"], "")
        self.assertEqual(got["ROOT"], "")
        self.assertIn("could not arm the diff-aware recorder", proc.stderr)


class WiringTest(unittest.TestCase):
    def test_pod_program_sources_record_env_and_names_no_process_to_kill(self) -> None:
        text = (_REPO_ROOT / ".buildkite/kubernetes/run.sh").read_text(encoding="utf-8")
        match = re.search(r"^IN_POD='(.*?)^'", text, flags=re.M | re.S)
        self.assertIsNotNone(match)
        program = match.group(1)
        self.assertIn(f". {_RECORD_ENV}", program)
        # The integration scripts kill -9 every process whose command line
        # names python or vllm; the pod program's own command line is this.
        self.assertNotIn("python", program.lower())
        self.assertNotIn("vllm", program.lower())

    def test_switch_is_forwarded_into_the_pod(self) -> None:
        text = (_REPO_ROOT / ".buildkite/kubernetes/common.sh").read_text(
            encoding="utf-8"
        )
        match = re.search(r"^FORWARD=\((.*?)^\)", text, flags=re.M | re.S)
        self.assertIsNotNone(match)
        names = re.sub(r"#.*", "", match.group(1)).split()
        self.assertIn("CI_DIFF_AWARE_RECORD", names)


@unittest.skipIf(sys.version_info < (3, 12), "fnrec needs sys.monitoring")
class RecorderTest(unittest.TestCase):
    def test_records_the_functions_a_process_enters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "fakepkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                textwrap.dedent(
                    """\
                    def entered():
                        return 1


                    def never_called():
                        return 2
                    """
                ),
                encoding="utf-8",
            )
            out = root / "out"
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(_RECORDER_DIR), str(root)]),
                "FNREC_PACKAGE": "fakepkg",
                "FNREC_OUT": str(out),
                "FNREC_ROOT": str(pkg),
            }
            subprocess.run(
                [sys.executable, "-c", "import fnrec, fakepkg; fakepkg.entered()"],
                env=env,
                check=True,
            )
            records = list(out.glob("fn.*.txt"))
            self.assertEqual(len(records), 1, sorted(p.name for p in out.iterdir()))
            text = records[0].read_text(encoding="utf-8")
            self.assertTrue(text.startswith("#start"))
            # The header line carries argv, which names `entered`; check the
            # records after it.
            body = text.split("\n", 1)[1]
            self.assertIn("entered", body)
            self.assertNotIn("never_called", body)

    def test_does_nothing_without_its_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("FNREC_")
            }
            env["PYTHONPATH"] = str(_RECORDER_DIR)
            subprocess.run(
                [sys.executable, "-c", "import fnrec, json; json.dumps(1)"],
                env=env,
                check=True,
            )
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
