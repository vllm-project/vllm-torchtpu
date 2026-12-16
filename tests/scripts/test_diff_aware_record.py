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

import multiprocessing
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
_UNSET = "<unset>"


def _source_record_env(
    env: dict[str, str], cwd: pathlib.Path
) -> subprocess.CompletedProcess[str]:
    """Source record_env.sh in a fresh bash and print what it left set."""
    names = (
        "FNREC_OUT",
        "FNREC_ROOT",
        "FNREC_PACKAGE",
        "FNREC_TESTS_ROOT",
        "ARTIFACTS_DIR",
        "diff_aware_upload",
    )
    script = f". {_REPO_ROOT / _RECORD_ENV}\n" + "".join(
        f'echo "{name}=${{{name}-{_UNSET}}}"\n' for name in names
    )
    return subprocess.run(
        ["bash", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _left_set(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)


class RecordEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        # Stubs stand in for python3 (install.py) and buildkite-agent, so the
        # test never writes into this interpreter's site-packages. PATH holds
        # only the stubs and the system tools, so a real buildkite-agent on
        # the machine cannot leak in.
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.base_env = {"PATH": os.pathsep.join([str(self.bin), "/usr/bin", "/bin"])}

    def _stub(self, name: str, body: str) -> None:
        stub = self.bin / name
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)

    def test_off_unless_switch_is_1(self) -> None:
        self._stub("python3", "echo should-not-run; exit 1")
        self._stub("buildkite-agent", "exit 0")
        for value in (None, "", "0", "true"):
            env = dict(self.base_env)
            if value is not None:
                env["CI_DIFF_AWARE_RECORD"] = value
            got = _left_set(_source_record_env(env, self.tmp))
            for name in ("FNREC_OUT", "FNREC_ROOT", "diff_aware_upload"):
                self.assertEqual(got[name], _UNSET, (value, name))
        self.assertFalse((self.tmp / "diff_aware_recordings").exists())

    def test_on_arms_the_recorder_and_leaves_artifacts_dir_alone(self) -> None:
        self._stub("python3", "echo /fake/vllm_torchtpu")
        self._stub("buildkite-agent", "exit 0")
        for i, artifacts in enumerate((None, "", "results")):
            with self.subTest(artifacts=artifacts):
                # A fresh directory each time, so is_dir() below can fail.
                cwd = self.tmp / f"cwd{i}"
                cwd.mkdir()
                env = {
                    **self.base_env,
                    "CI_DIFF_AWARE_RECORD": "1",
                    "BUILDKITE_STEP_KEY": "unit_tests_general_pr",
                    "BUILDKITE_PARALLEL_JOB": "2",
                }
                if artifacts is not None:
                    env["ARTIFACTS_DIR"] = artifacts
                got = _left_set(_source_record_env(env, cwd))
                expected = (
                    cwd.resolve()
                    / "diff_aware_recordings/fnrec/unit_tests_general_pr/2"
                )
                self.assertEqual(pathlib.Path(got["FNREC_OUT"]).resolve(), expected)
                self.assertTrue(expected.is_dir())
                self.assertEqual(got["FNREC_ROOT"], "/fake/vllm_torchtpu")
                self.assertEqual(got["FNREC_PACKAGE"], "vllm_torchtpu")
                self.assertEqual(
                    pathlib.Path(got["FNREC_TESTS_ROOT"]).resolve(),
                    (cwd / "tests").resolve(),
                )
                self.assertEqual(got["diff_aware_upload"], "diff_aware_recordings")
                self.assertEqual(
                    got["ARTIFACTS_DIR"], _UNSET if artifacts is None else artifacts
                )

    def test_no_buildkite_agent_runs_unrecorded(self) -> None:
        # The prod image has no buildkite-agent, so nothing could upload.
        self._stub("python3", "echo /fake/vllm_torchtpu")
        env = {**self.base_env, "CI_DIFF_AWARE_RECORD": "1", "ARTIFACTS_DIR": ""}
        proc = _source_record_env(env, self.tmp)
        got = _left_set(proc)
        for name in ("FNREC_OUT", "FNREC_ROOT", "diff_aware_upload"):
            self.assertEqual(got[name], _UNSET, name)
        self.assertEqual(got["ARTIFACTS_DIR"], "")
        self.assertIn("no buildkite-agent", proc.stderr)

    def test_failed_install_warns_and_leaves_the_recorder_off(self) -> None:
        self._stub("python3", "exit 1")
        self._stub("buildkite-agent", "exit 0")
        env = {**self.base_env, "CI_DIFF_AWARE_RECORD": "1"}
        proc = _source_record_env(env, self.tmp)
        got = _left_set(proc)
        for name in ("FNREC_OUT", "FNREC_ROOT", "diff_aware_upload", "ARTIFACTS_DIR"):
            self.assertEqual(got[name], _UNSET, name)
        self.assertIn("could not arm the diff-aware recorder", proc.stderr)


class WiringTest(unittest.TestCase):
    def _pod_program(self) -> str:
        text = (_REPO_ROOT / ".buildkite/kubernetes/run.sh").read_text(encoding="utf-8")
        match = re.search(r"^IN_POD='(.*?)^'", text, flags=re.M | re.S)
        self.assertIsNotNone(match)
        assert match is not None
        return match.group(1)

    def test_pod_program_sources_record_env_and_names_no_process_to_kill(self) -> None:
        program = self._pod_program()
        self.assertIn(f". {_RECORD_ENV}", program)
        # The integration scripts kill -9 every process whose command line
        # names python or vllm; the pod program's own command line is this.
        self.assertNotIn("python", program.lower())
        self.assertNotIn("vllm", program.lower())

    def test_lost_recordings_never_fail_the_step(self) -> None:
        """Runs the pod program with the recorder armed and an upload that
        fails: the step's own exit code must come through unchanged."""
        program = self._pod_program()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # The program sources record_env.sh by its repo-relative path.
            target = root / _RECORD_ENV
            target.parent.mkdir(parents=True)
            target.write_text(
                (_REPO_ROOT / _RECORD_ENV).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stubs = {
                # Stands in for install.py, which prints the package root.
                "python3": "echo /fake/vllm_torchtpu",
                "buildkite-agent": '[ "$1 $2" = "artifact upload" ] && exit 1\nexit 0',
            }
            for name, body in stubs.items():
                stub = bin_dir / name
                stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
                stub.chmod(0o755)
            env = {
                "PATH": os.pathsep.join([str(bin_dir), "/usr/bin", "/bin"]),
                "CI_DIFF_AWARE_RECORD": "1",
            }
            for command, expected in ((["true"], 0), (["sh", "-c", "exit 3"], 3)):
                with self.subTest(command=command):
                    proc = subprocess.run(
                        ["bash", "-c", program, "--", *command],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, expected, proc.stderr)
                    self.assertIn("Diff-aware recording on", proc.stdout)
                    self.assertIn(
                        "could not upload the diff-aware recordings", proc.stderr
                    )

    def test_switch_is_forwarded_into_the_pod(self) -> None:
        text = (_REPO_ROOT / ".buildkite/kubernetes/common.sh").read_text(
            encoding="utf-8"
        )
        match = re.search(r"^FORWARD=\((.*?)^\)", text, flags=re.M | re.S)
        self.assertIsNotNone(match)
        assert match is not None
        names = re.sub(r"#.*", "", match.group(1)).split()
        self.assertIn("CI_DIFF_AWARE_RECORD", names)


@unittest.skipIf(sys.version_info < (3, 12), "fnrec needs sys.monitoring")
class RecorderTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.pkg = self.root / "fakepkg"
        self.pkg.mkdir()
        (self.pkg / "__init__.py").write_text(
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
        self.tests_dir = self.root / "mytests"
        self.tests_dir.mkdir()
        (self.tests_dir / "helper_mod.py").write_text(
            "def helper_fn():\n    return 3\n", encoding="utf-8"
        )
        self.out = self.root / "out"
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FNREC_") and key != "PYTEST_PLUGINS"
        }
        self.env["PYTHONPATH"] = os.pathsep.join(
            [str(_RECORDER_DIR), str(self.root), str(self.tests_dir)]
        )

    def _run(self, code: str, **fnrec: str) -> str:
        return subprocess.run(
            [sys.executable, "-c", f"import fnrec\n{code}"],
            env={**self.env, **fnrec},
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def _record_body(self) -> str:
        records = list(self.out.glob("fn.*.txt"))
        self.assertEqual(len(records), 1, sorted(p.name for p in self.out.iterdir()))
        text = records[0].read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#start"))
        # The header line carries argv, which names the functions called;
        # check the records after it.
        return text.split("\n", 1)[1]

    def test_records_the_functions_a_process_enters(self) -> None:
        stdout = self._run(
            "import os, fakepkg\nfakepkg.entered()\n"
            "print(os.environ.get('PYTEST_PLUGINS'))",
            FNREC_PACKAGE="fakepkg",
            FNREC_OUT=str(self.out),
            FNREC_ROOT=str(self.pkg),
        )
        body = self._record_body()
        self.assertIn(f"{self.pkg / '__init__.py'}\tentered\t1", body)
        self.assertNotIn("never_called", body)
        self.assertEqual(stdout.strip(), "fnrec_pytest")

    def test_records_functions_under_the_tests_root(self) -> None:
        self._run(
            "import fakepkg, helper_mod\nfakepkg.entered()\nhelper_mod.helper_fn()",
            FNREC_PACKAGE="fakepkg",
            FNREC_OUT=str(self.out),
            FNREC_ROOT=str(self.pkg),
            FNREC_TESTS_ROOT=str(self.tests_dir),
        )
        body = self._record_body()
        self.assertIn(f"#tests\t{self.tests_dir}{os.sep}", body)
        self.assertIn(f"{self.tests_dir / 'helper_mod.py'}\thelper_fn\t1", body)

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(), "needs the fork start method"
    )
    def test_forked_multiprocessing_child_marks_its_clean_exit(self) -> None:
        # A multiprocessing child exits through os._exit() and clears the
        # finalizers it inherited, so only hooks armed after that write #end;
        # a record without #end reads as a killed process.
        self._run(
            "import multiprocessing, fakepkg\n"
            "fakepkg.entered()\n"
            "ctx = multiprocessing.get_context('fork')\n"
            "child = ctx.Process(target=fakepkg.entered)\n"
            "child.start()\n"
            "child.join()\n"
            "assert child.exitcode == 0, child.exitcode",
            FNREC_PACKAGE="fakepkg",
            FNREC_OUT=str(self.out),
            FNREC_ROOT=str(self.pkg),
        )
        records = sorted(self.out.glob("fn.*.txt"))
        self.assertEqual(len(records), 2, [p.name for p in records])
        for record in records:
            text = record.read_text(encoding="utf-8")
            self.assertIn("\tentered\t1\n", text, record.name)
            self.assertIn("\n#end\t", text, record.name)

    def test_stays_off_unless_out_and_root_are_both_set(self) -> None:
        # Every Python process of a recorded pod loads fnrec; with only one of
        # the two set it must not arm its import trigger, name its pytest
        # plugin or create the directory.
        probe = (
            "import os, sys\n"
            "print(os.environ.get('PYTEST_PLUGINS', '-'))\n"
            "print(any(type(f).__name__ == '_VllmImportTrigger'"
            " for f in sys.meta_path))\n"
            "import fakepkg\nfakepkg.entered()"
        )
        for only in ({"FNREC_OUT": str(self.out)}, {"FNREC_ROOT": str(self.pkg)}):
            with self.subTest(only=sorted(only)):
                stdout = self._run(probe, FNREC_PACKAGE="fakepkg", **only)
                self.assertEqual(stdout.split(), ["-", "False"])
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
