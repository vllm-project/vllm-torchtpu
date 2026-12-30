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
vllm-project/ci-infra) and record_env.sh, which run.sh, single_host_engine.sh
and multihost_entry.sh source when CI_DIFF_AWARE_RECORD=1.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import multiprocessing
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

import yaml  # pyrefly: ignore[missing-import]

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


def _write_stub(bin_dir: pathlib.Path, name: str, body: str) -> None:
    """Write an executable /bin/sh stub for `name` into `bin_dir`."""
    stub = bin_dir / name
    stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    stub.chmod(0o755)


def _log_stub(log: pathlib.Path) -> str:
    """A stub body that appends its arguments to `log` and succeeds."""
    return f'echo "$*" >> "{log}"\nexit 0'


_FAIL_UPLOAD = '[ "$1 $2" = "artifact upload" ] && exit 1\nexit 0'
_UPLOAD = "artifact upload diff_aware_recordings/**/*"
_UPLOAD_WARNING = "could not upload the diff-aware recordings"
_SINGLE = ".buildkite/kubernetes/single_host_engine.sh"
_MULTI = ".buildkite/kubernetes/multihost_entry.sh"
_MH_STEP = "vllm_torchtpu_multihost_presubmit"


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
        _write_stub(self.bin, name, body)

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
        # The stub stands in for install.py, and fails unless record_env.sh
        # runs it with the package and output directory set.
        self._stub(
            "python3",
            f'[ "$1" = {_RECORDER_DIR.relative_to(_REPO_ROOT)}/install.py ]'
            ' && [ "$FNREC_PACKAGE" = vllm_torchtpu ] && [ -d "$FNREC_OUT" ]'
            " || exit 1\necho /fake/vllm_torchtpu",
        )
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

    def test_pod_tag_nests_output_directory(self) -> None:
        self._stub("python3", "echo /fake/vllm_torchtpu")
        self._stub("buildkite-agent", "exit 0")
        env = {
            **self.base_env,
            "CI_DIFF_AWARE_RECORD": "1",
            "BUILDKITE_STEP_KEY": "integration_qwen35_gpc_correctness",
            "BUILDKITE_PARALLEL_JOB": "0",
            "DIFF_AWARE_POD": "worker",
        }
        got = _left_set(_source_record_env(env, self.tmp))
        expected = (
            self.tmp.resolve()
            / "diff_aware_recordings/fnrec/integration_qwen35_gpc_correctness/0/worker"
        )
        self.assertEqual(pathlib.Path(got["FNREC_OUT"]).resolve(), expected)
        self.assertTrue(expected.is_dir())
        self.assertEqual(got["diff_aware_upload"], "diff_aware_recordings")

    def test_diff_aware_run_returns_rc_and_clears_its_term_trap(self) -> None:
        # Left armed, the trap would turn a SIGTERM during multihost_entry.sh's
        # publish_results into exit 143 and skip publishing; as PID 1 without a
        # trap, the script ignores SIGTERM there, as it does when not recording.
        script = (
            f". {_REPO_ROOT / _RECORD_ENV}\n"
            "diff_aware_run sh -c 'exit 3'\n"
            'echo "rc=$?"\n'
            "trap -p TERM\n"
        )
        proc = subprocess.run(
            ["bash", "-c", script],
            cwd=self.tmp,
            env=self.base_env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.splitlines(), ["rc=3"], proc.stderr)

    def test_each_upload_first_lists_the_files_it_sends(self) -> None:
        # build_map.py trusts a folder only when a manifest lists what it sent,
        # so the manifest must be there when the upload starts. The agent stub
        # counts the manifests it sees then. The manifest is named by the job's
        # retry, which build_map.py checks against the recordings' own
        # BUILDKITE_RETRY_COUNT; both read an unset one as 0.
        self._stub("python3", "echo /fake/vllm_torchtpu")
        for retry, prefix in (("2", "manifest.2."), (None, "manifest.0.")):
            with self.subTest(retry=retry):
                self._check_upload_lists_its_files(retry, prefix)

    def _check_upload_lists_its_files(self, retry: str | None, prefix: str) -> None:
        cwd = self.tmp / f"lists{retry}"
        cwd.mkdir()
        seen = cwd / "seen.txt"
        self._stub(
            "buildkite-agent",
            f'ls "$FNREC_OUT" | grep -c "^manifest\\." >> "{seen}"\nexit 0',
        )
        script = (
            f". {_REPO_ROOT / _RECORD_ENV}\n"
            "diff_aware_upload_recordings\n"
            # Only the empty marker install.py writes: one empty manifest.
            ': > "$FNREC_OUT/pytest.installed"\n'
            "diff_aware_upload_recordings\n"
            'echo x > "$FNREC_OUT/fn.h.a.1.txt"\n'
            'echo x > "$FNREC_OUT/pytest.1.jsonl"\n'
            # An empty recording (the recorder failed in that process) is
            # still listed; the empty marker never is.
            ': > "$FNREC_OUT/fn.h.e.9.txt"\n'
            "diff_aware_upload_recordings\n"
            'echo x > "$FNREC_OUT/fn.h.b.2.txt"\n'
            "diff_aware_upload_recordings\n"
        )
        env = {**self.base_env, "CI_DIFF_AWARE_RECORD": "1"}
        if retry is not None:
            env["BUILDKITE_RETRY_COUNT"] = retry
        proc = subprocess.run(
            ["bash", "-c", script],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("WARNING", proc.stderr)
        # None for the empty folder, then one more per upload.
        self.assertEqual(seen.read_text(encoding="utf-8").split(), ["0", "1", "2", "3"])
        out = cwd / "diff_aware_recordings/fnrec/step/0"
        manifests = sorted(out.glob("manifest.*.txt"))
        self.assertTrue(all(p.name.startswith(prefix) for p in manifests), manifests)
        self.assertEqual(
            sorted(p.name for p in out.iterdir() if p not in manifests),
            [
                "fn.h.a.1.txt",
                "fn.h.b.2.txt",
                "fn.h.e.9.txt",
                "pytest.1.jsonl",
                "pytest.installed",
            ],
        )
        self.assertEqual(
            sorted(sorted(p.read_text(encoding="utf-8").split()) for p in manifests),
            [
                [],
                ["fn.h.a.1.txt", "fn.h.b.2.txt", "fn.h.e.9.txt", "pytest.1.jsonl"],
                ["fn.h.a.1.txt", "fn.h.e.9.txt", "pytest.1.jsonl"],
            ],
        )

    def test_a_failed_manifest_write_leaves_no_temp_file_and_still_uploads(
        self,
    ) -> None:
        uploads = self.tmp / "uploads.log"
        self._stub("python3", "echo /fake/vllm_torchtpu")
        self._stub("buildkite-agent", _log_stub(uploads))
        self._stub("mv", "exit 1")
        script = (
            f". {_REPO_ROOT / _RECORD_ENV}\n"
            'touch "$FNREC_OUT/fn.h.a.1.txt"\n'
            "diff_aware_upload_recordings\n"
            'echo "rc=$?"\n'
        )
        proc = subprocess.run(
            ["bash", "-c", script],
            cwd=self.tmp,
            env={**self.base_env, "CI_DIFF_AWARE_RECORD": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.stdout.splitlines()[-1], "rc=0", proc.stderr)
        self.assertIn("could not list the diff-aware recordings", proc.stderr)
        self.assertIn(_UPLOAD, uploads.read_text(encoding="utf-8"))
        out = self.tmp / "diff_aware_recordings/fnrec/step/0"
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["fn.h.a.1.txt"])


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
                "buildkite-agent": _FAIL_UPLOAD,
            }
            for name, body in stubs.items():
                _write_stub(bin_dir, name, body)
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
                    self.assertIn(_UPLOAD_WARNING, proc.stderr)

    def test_switch_is_forwarded_into_the_pod(self) -> None:
        text = (_REPO_ROOT / ".buildkite/kubernetes/common.sh").read_text(
            encoding="utf-8"
        )
        match = re.search(r"^FORWARD=\((.*?)^\)", text, flags=re.M | re.S)
        self.assertIsNotNone(match)
        assert match is not None
        names = re.sub(r"#.*", "", match.group(1)).split()
        self.assertIn("CI_DIFF_AWARE_RECORD", names)

    def test_multihost_manifests_use_recorded_entrypoints(self) -> None:
        manifests_dir = _REPO_ROOT / ".buildkite/kubernetes/manifests/workloads"
        for name in (
            "qwen3.5-gpc-two-replica.yaml",
            "qwen3.5-p8d8-disagg.yaml",
            "dsv4-pd-disagg.yaml",
            "ray-multihost-slice.yaml",
        ):
            raw = (manifests_dir / name).read_text(encoding="utf-8")
            # Manifests use ${VAR} placeholders; swap in plain tokens so PyYAML
            # parses the structure cleanly.
            doc = yaml.safe_load(re.sub(r"\$\{[A-Z0-9_]+\}", "placeholder", raw))
            jobs = doc["spec"]["replicatedJobs"]
            self.assertTrue(jobs, name)
            for job in jobs:
                containers = job["template"]["spec"]["template"]["spec"]["containers"]
                for container in containers:
                    args_text = " ".join(container.get("args") or [])
                    self.assertTrue(
                        ".buildkite/kubernetes/single_host_engine.sh" in args_text
                        or ".buildkite/kubernetes/multihost_entry.sh" in args_text,
                        (name, job["name"], container["name"]),
                    )


class MultihostRecordingTest(unittest.TestCase):
    """Runs the real single_host_engine.sh and multihost_entry.sh scripts."""

    _SCRIPTS = (
        ".buildkite/scripts/diff_aware/record_env.sh",
        ".buildkite/kubernetes/single_host_engine.sh",
        ".buildkite/kubernetes/multihost_entry.sh",
        ".buildkite/kubernetes/multihost_lib.sh",
    )

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    # alive_nodes asks python3 how many Ray nodes are up; this answers 2.
    _ALIVE = (
        'if [ "$1" = "-c" ]; then\n'
        "  p=$(printf '%s' \"$2\" | sed -n \"s/.*open('\\([^']*\\)'.*/\\1/p\")\n"
        '  [ -n "$p" ] && echo 2 > "$p"\n'
        "  exit 0\n"
        "fi\n"
    )
    # install.py prints the package root, and fails unless record_env.sh passes
    # the package and output directory.
    _INSTALL = (
        'if [ "$1" = ".buildkite/scripts/diff_aware/install.py" ]; then\n'
        '  [ "$FNREC_PACKAGE" = vllm_torchtpu ] && [ -d "$FNREC_OUT" ] || exit 1\n'
        "  echo /fake/vllm_torchtpu\n"
        "  exit 0\n"
        "fi\n" + _ALIVE + "exit 1"
    )

    def _make_env(
        self, name: str, stubs: dict[str, str], *, lib_suffix: str = ""
    ) -> tuple[pathlib.Path, dict[str, str]]:
        """Copy the scripts under test into a fresh root, with `stubs` first
        on PATH. `lib_suffix` is appended to the copy of multihost_lib.sh, so
        a test can override one of its functions."""
        root = self.tmp / name
        for rel in self._SCRIPTS:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            if rel.endswith("multihost_lib.sh"):
                text += lib_suffix
            dst.write_text(text, encoding="utf-8")
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        for cmd, body in stubs.items():
            _write_stub(bin_dir, cmd, body)
        env = {"PATH": os.pathsep.join([str(bin_dir), "/usr/bin", "/bin"])}
        return root, env

    def _slice_env(self, root: pathlib.Path, env: dict[str, str], index: int) -> None:
        """Set what multihost_entry.sh reads on host `index` of a 2-host slice."""
        env.update(
            {
                "REPO_DIR": str(root),
                "HEAD_HOST": "127.0.0.1",
                "NUM_HOSTS": "2",
                "JOB_COMPLETION_INDEX": str(index),
                "BUILDKITE_STEP_KEY": _MH_STEP,
            }
        )

    def _wait_file(self, path: pathlib.Path, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.is_file():
                return
            time.sleep(0.05)
        self.fail(f"timed out waiting for {path}")

    def _run(
        self,
        args: list[str],
        root: pathlib.Path,
        env: dict[str, str],
        *,
        sigterm_when: pathlib.Path | None = None,
    ) -> tuple[int, str]:
        """Run `bash <args>` in its own process group; return (rc, stderr).

        With `sigterm_when`, send the script SIGTERM once that file exists.
        The group is killed afterwards, so a child the script leaves behind
        (as Kubernetes would kill it) never outlives the test. stderr goes to
        a file rather than a pipe: such a child would hold a pipe open, and
        an unread pipe could fill and block the script.
        """
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err:
            proc = subprocess.Popen(
                ["bash", *args],
                cwd=root,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=err,
                start_new_session=True,
            )
            try:
                if sigterm_when is not None:
                    self._wait_file(sigterm_when)
                    proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=15)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                if proc.poll() is None:
                    proc.wait()
            err.seek(0)
            return rc, err.read()

    def test_single_host_engine_off_and_unrecorded_fallbacks(self) -> None:
        # Off: never calls install.py or creates diff_aware_recordings.
        root, base = self._make_env(
            "off",
            {
                "python3": "echo should-not-run >&2; exit 1",
                "buildkite-agent": "echo should-not-upload >&2; exit 1",
            },
        )
        for value in (None, "0"):
            for rc in (0, 4):
                env = dict(base)
                if value is not None:
                    env["CI_DIFF_AWARE_RECORD"] = value
                got, stderr = self._run([_SINGLE, "sh", "-c", f"exit {rc}"], root, env)
                self.assertEqual(got, rc, stderr)
                self.assertFalse((root / "diff_aware_recordings").exists())

        # On without buildkite-agent, and with a failing install.py: warns and
        # still runs the command unrecorded with its own exit code.
        for case, stubs, warning in (
            ("no_agent", {"python3": "echo /fake/vllm_torchtpu"}, "no buildkite-agent"),
            (
                "bad_install",
                {"python3": "exit 1", "buildkite-agent": "exit 0"},
                "could not arm the diff-aware recorder",
            ),
        ):
            with self.subTest(case=case):
                c_root, c_env = self._make_env(case, stubs)
                c_env["CI_DIFF_AWARE_RECORD"] = "1"
                for rc in (0, 4):
                    got, stderr = self._run(
                        [_SINGLE, "sh", "-c", f"exit {rc}"], c_root, c_env
                    )
                    self.assertEqual(got, rc, stderr)
                    self.assertIn(warning, stderr)

    def test_single_host_engine_records_uploads_and_preserves_exit_code(self) -> None:
        cases = (
            ("ROLE", "head", "head"),
            ("GPC_ROLE", "worker", "worker"),
            # Neither ROLE nor GPC_ROLE set: falls back to hostname -s.
            (None, None, "fake-pod-0"),
        )
        for role_var, role_val, expected_pod in cases:
            with self.subTest(role_var=role_var, expected_pod=expected_pod):
                uploads_log = self.tmp / f"uploads_{expected_pod}.log"
                stubs = {
                    "python3": "echo /fake/vllm_torchtpu",
                    "buildkite-agent": _log_stub(uploads_log),
                }
                if role_var is None:
                    stubs["hostname"] = f"echo {expected_pod}"
                root, env = self._make_env(f"rec_{expected_pod}", stubs)
                env.update(
                    {
                        "CI_DIFF_AWARE_RECORD": "1",
                        "BUILDKITE_STEP_KEY": "step_multi",
                        "BUILDKITE_PARALLEL_JOB": "0",
                    }
                )
                if role_var is not None and role_val is not None:
                    env[role_var] = role_val
                # The manifests set STREAM_LOG, so one case runs the tail
                # start and kill under the script's set -euo pipefail.
                stream_dir = root / "engine_logs"
                if role_var == "ROLE":
                    env["STREAM_LOG"] = str(stream_dir / "head.log")
                seen_file = root / "seen.txt"
                show = (
                    f'printf "%s\\n%s\\n%s\\n" "$FNREC_OUT" "$FNREC_ROOT" '
                    f'"$FNREC_PACKAGE" > "{seen_file}"'
                )
                rc, stderr = self._run([_SINGLE, "sh", "-c", show], root, env)
                self.assertEqual(rc, 0, stderr)
                lines = seen_file.read_text(encoding="utf-8").splitlines()
                expected_out = (
                    root.resolve()
                    / f"diff_aware_recordings/fnrec/step_multi/0/{expected_pod}"
                )
                self.assertEqual(pathlib.Path(lines[0]).resolve(), expected_out)
                self.assertEqual(lines[1], "/fake/vllm_torchtpu")
                self.assertEqual(lines[2], "vllm_torchtpu")
                self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))
                self.assertEqual(stream_dir.is_dir(), role_var == "ROLE")

        # A failing upload only warns and preserves the command's exit code.
        root, env = self._make_env(
            "fail_upload",
            {"python3": "echo /fake/vllm_torchtpu", "buildkite-agent": _FAIL_UPLOAD},
        )
        env.update({"CI_DIFF_AWARE_RECORD": "1", "ROLE": "head"})
        for rc in (0, 3):
            got, stderr = self._run([_SINGLE, "sh", "-c", f"exit {rc}"], root, env)
            self.assertEqual(got, rc, stderr)
            self.assertIn(_UPLOAD_WARNING, stderr)

    def test_single_host_engine_uploads_on_sigterm(self) -> None:
        # The trap only uploads and exits: it neither stops nor waits for the
        # child, which here ignores SIGTERM and would otherwise run for 30s.
        uploads_log = self.tmp / "term_uploads.log"
        root, env = self._make_env(
            "term",
            {
                "python3": "echo /fake/vllm_torchtpu",
                "buildkite-agent": _log_stub(uploads_log),
            },
        )
        ready = root / "ready"
        env.update(
            {
                "CI_DIFF_AWARE_RECORD": "1",
                "BUILDKITE_STEP_KEY": "step_term",
                "ROLE": "decode",
            }
        )
        cmd = f'trap "" TERM; touch "{ready}"; exec sleep 30'
        rc, stderr = self._run(
            [_SINGLE, "bash", "-c", cmd], root, env, sigterm_when=ready
        )
        self.assertEqual(rc, 143, stderr)
        self.assertTrue(uploads_log.is_file(), stderr)
        self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))

    def test_recorded_command_keeps_sigint(self) -> None:
        # Without job control, bash starts a background command with SIGINT
        # ignored. diff_aware_run restores it, so a recorded Python process
        # still installs its KeyboardInterrupt handler. A subshell may reset
        # those signals only since bash 4.4 (POSIX interpretation 751); macOS
        # still ships bash 3.2, so this runs on CI's bash, not there.
        version = subprocess.run(
            ["bash", "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'],
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        if tuple(int(v) for v in version) < (4, 4):
            self.skipTest(f"bash {'.'.join(version)} cannot reset SIGINT")
        # A shell started with SIGINT or SIGQUIT already ignored can never
        # reset it, so the check means nothing if this test process ignores
        # either.
        if signal.SIG_IGN in (
            signal.getsignal(signal.SIGINT),
            signal.getsignal(signal.SIGQUIT),
        ):
            self.skipTest("this test process ignores SIGINT or SIGQUIT")
        probe = (
            "import signal, sys; open(sys.argv[1], 'w').write(str("
            "signal.getsignal(signal.SIGINT) is signal.default_int_handler"
            " and signal.getsignal(signal.SIGQUIT) == signal.SIG_DFL))"
        )
        for script in (_SINGLE, _MULTI):
            with self.subTest(script=script):
                name = pathlib.Path(script).stem
                root, env = self._make_env(
                    f"sigint_{name}",
                    {
                        "python3": self._INSTALL,
                        "ray": "exit 0",
                        "buildkite-agent": "exit 0",
                    },
                )
                env["CI_DIFF_AWARE_RECORD"] = "1"
                if script == _MULTI:
                    self._slice_env(root, env, 0)
                out = root / "sigint.txt"
                rc, stderr = self._run(
                    [script, sys.executable, "-c", probe, str(out)], root, env
                )
                self.assertEqual(rc, 0, stderr)
                self.assertEqual(out.read_text(encoding="utf-8"), "True")

    def test_multihost_entry_head_records_and_preserves_exit_code(self) -> None:
        # Off: runs head without calling install.py or uploading recordings.
        off_root, off_env = self._make_env(
            "mh_head_off",
            {
                "python3": self._ALIVE + "echo unexpected-python >&2; exit 1",
                "ray": "exit 0",
                "buildkite-agent": "echo unexpected-upload >&2; exit 1",
            },
        )
        self._slice_env(off_root, off_env, 0)
        rc, stderr = self._run([_MULTI, "true"], off_root, off_env)
        self.assertEqual(rc, 0, stderr)
        self.assertFalse((off_root / "diff_aware_recordings").exists())

        # On: records under host-0, uploads, and a failing upload never alters
        # the step's exit code.
        ray_log = self.tmp / "mh_head_ray.log"
        uploads_log = self.tmp / "mh_head_uploads.log"
        root, env = self._make_env(
            "mh_head_on",
            {
                "python3": self._INSTALL,
                "ray": _log_stub(ray_log),
                "buildkite-agent": (
                    f'echo "$*" >> "{uploads_log}"\n'
                    '[ "${FAIL_UPLOAD:-0}" = "1" ] && exit 1\nexit 0'
                ),
            },
        )
        self._slice_env(root, env, 0)
        env["CI_DIFF_AWARE_RECORD"] = "1"
        seen_file = root / "seen.txt"
        show = f'printf "%s\\n" "$FNREC_OUT" > "{seen_file}"'
        rc, stderr = self._run([_MULTI, "sh", "-c", show], root, env)
        self.assertEqual(rc, 0, stderr)
        expected_out = (
            root.resolve() / f"diff_aware_recordings/fnrec/{_MH_STEP}/0/host-0"
        )
        self.assertEqual(
            pathlib.Path(seen_file.read_text(encoding="utf-8").strip()).resolve(),
            expected_out,
        )
        ray_calls = ray_log.read_text(encoding="utf-8").splitlines()
        self.assertFalse(any(c.startswith("stop") for c in ray_calls), ray_calls)
        self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))

        for want in (0, 3):
            rc, stderr = self._run(
                [_MULTI, "sh", "-c", f"exit {want}"],
                root,
                {**env, "FAIL_UPLOAD": "1"},
            )
            self.assertEqual(rc, want, stderr)
            self.assertIn(_UPLOAD_WARNING, stderr)

        # SIGTERM on index 0 uploads and exits at once, without waiting for the
        # head's driver command (which ignores SIGTERM here).
        ready = root / "head_ready"
        head_cmd = f'trap "" TERM; touch "{ready}"; exec sleep 30'
        uploads_log.unlink(missing_ok=True)
        rc, stderr = self._run(
            [_MULTI, "bash", "-c", head_cmd], root, env, sigterm_when=ready
        )
        self.assertEqual(rc, 143, stderr)
        self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))

    def test_multihost_entry_worker_uploads_on_sigterm(self) -> None:
        ray_log = self.tmp / "mh_worker_ray.log"
        uploads_log = self.tmp / "mh_worker_uploads.log"
        ready = self.tmp / "mh_worker_ready"
        root, env = self._make_env(
            "mh_worker",
            {
                "python3": "echo /fake/vllm_torchtpu",
                # Lets head_listening succeed so run_worker joins and waits.
                "timeout": "exit 0",
                "ray": (
                    f'echo "$*" >> "{ray_log}"\n'
                    f'if [ "$1" = "start" ]; then\n'
                    f'  printf "%s\\n" "$FNREC_OUT" > "{ready}"\n'
                    "fi\n"
                    "exit 0"
                ),
                "buildkite-agent": _log_stub(uploads_log),
            },
        )
        self._slice_env(root, env, 1)
        env["CI_DIFF_AWARE_RECORD"] = "1"
        rc, stderr = self._run([_MULTI, "true"], root, env, sigterm_when=ready)
        self.assertEqual(rc, 143, stderr)
        expected_out = (
            root.resolve() / f"diff_aware_recordings/fnrec/{_MH_STEP}/0/host-1"
        )
        self.assertEqual(
            pathlib.Path(ready.read_text(encoding="utf-8").strip()).resolve(),
            expected_out,
        )
        # The TERM handler only uploads; it never stops Ray.
        ray_calls = ray_log.read_text(encoding="utf-8").splitlines()
        self.assertFalse(any(c.startswith("stop") for c in ray_calls), ray_calls)
        self.assertTrue(uploads_log.is_file(), stderr)
        self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))

    def test_multihost_entry_worker_normal_exit_uploads(self) -> None:
        # The test's copy of multihost_lib.sh overrides wait_for_head_to_go so
        # the worker leaves at once instead of after the head's 20s window.
        leave_now = "\nwait_for_head_to_go() { return 0; }\n"
        for record in (True, False):
            with self.subTest(record=record):
                tag = "on" if record else "off"
                ray_log = self.tmp / f"mh_worker_exit_{tag}_ray.log"
                uploads_log = self.tmp / f"mh_worker_exit_{tag}_uploads.log"
                root, env = self._make_env(
                    f"mh_worker_exit_{tag}",
                    {
                        "python3": (
                            "echo /fake/vllm_torchtpu"
                            if record
                            else "echo should-not-run >&2; exit 1"
                        ),
                        # Lets head_listening succeed so run_worker joins.
                        "timeout": "exit 0",
                        "ray": _log_stub(ray_log),
                        "buildkite-agent": _log_stub(uploads_log),
                    },
                    lib_suffix=leave_now,
                )
                self._slice_env(root, env, 1)
                if record:
                    env["CI_DIFF_AWARE_RECORD"] = "1"
                rc, stderr = self._run([_MULTI, "true"], root, env)
                self.assertEqual(rc, 0, stderr)
                ray_calls = ray_log.read_text(encoding="utf-8").splitlines()
                # Same Ray teardown either way; recording only adds the upload.
                self.assertIn("stop --force", ray_calls)
                self.assertNotIn("stop", ray_calls)
                if record:
                    self.assertTrue(uploads_log.is_file(), stderr)
                    self.assertIn(_UPLOAD, uploads_log.read_text(encoding="utf-8"))
                else:
                    self.assertFalse(uploads_log.exists(), stderr)
                    self.assertFalse((root / "diff_aware_recordings").exists())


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
        # And the lines that ran, against a per-process file index.
        init = re.escape(str(self.pkg / "__init__.py"))
        match = re.search(rf"^#lf\t(\d+)\t{init}$", body, re.M)
        self.assertIsNotNone(match, body)
        assert match is not None
        self.assertRegex(body, rf"(?m)^#ln\t{match.group(1)}\t2$")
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

    def test_tests_root_env_fallback_ignores_site_packages_tests(self) -> None:
        site = self.root / "venv" / "lib" / "site-packages"
        (site / "tests").mkdir(parents=True)
        (site / "tests" / "__init__.py").write_text("", encoding="utf-8")
        self._run(
            "import tests, fakepkg, helper_mod\n"
            "fakepkg.entered()\nhelper_mod.helper_fn()",
            PYTHONPATH=os.pathsep.join([str(site), self.env["PYTHONPATH"]]),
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
        # a record without #end reads as a killed process. CI installs fnrec
        # into site-packages, where its own calls inside the fork hook are
        # recorded as #pkg, and libraries add fork hooks of their own after
        # fnrec's: both write before multiprocessing clears the finalizers.
        site = self.root / "venv" / "lib" / "site-packages"
        site.mkdir(parents=True)
        (site / "fnrec.py").write_text(
            (_RECORDER_DIR / "fnrec.py").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (site / "latehook.py").write_text(
            textwrap.dedent(
                """\
                import os


                def _in_child():
                    return None


                os.register_at_fork(after_in_child=_in_child)
                """
            ),
            encoding="utf-8",
        )
        layouts = {
            "checkout": [str(_RECORDER_DIR), str(self.root)],
            "site-packages": [str(site), str(self.root)],
        }
        cases = [
            (layout, target)
            for layout in layouts
            # None: a child that never enters a recorded function.
            for target in ("fakepkg.entered", "None")
        ]
        for i, (layout, target) in enumerate(cases):
            with self.subTest(layout=layout, target=target):
                out = self.root / f"out{i}"
                self._run(
                    "import multiprocessing, fakepkg\n"
                    + ("import latehook\n" if layout == "site-packages" else "")
                    + "fakepkg.entered()\n"
                    "ctx = multiprocessing.get_context('fork')\n"
                    f"child = ctx.Process(target={target})\n"
                    "child.start()\n"
                    "child.join()\n"
                    "assert child.exitcode == 0, child.exitcode",
                    PYTHONPATH=os.pathsep.join(layouts[layout]),
                    FNREC_PACKAGE="fakepkg",
                    FNREC_OUT=str(out),
                    FNREC_ROOT=str(self.pkg),
                )
                records = sorted(out.glob("fn.*.txt"))
                self.assertEqual(len(records), 2, [p.name for p in records])
                for record in records:
                    text = record.read_text(encoding="utf-8")
                    self.assertIn("\n#end\t", text, record.name)
                    if target == "fakepkg.entered":
                        # restart_events lets the child record what the
                        # parent already entered.
                        self.assertIn("\tentered\t1\n", text, record.name)

    def test_install_and_pytest_plugin_end_to_end(self) -> None:
        """install.py into a real venv, then a real pytest run in it: the
        plugin every recorded pytest loads must import and record.

        The venv has no system site-packages on purpose: install.py picks
        vllm's site directory when vllm is installed, which in the CI image
        would be the real one. pytest comes in through PYTHONPATH instead,
        which is not a site directory.
        """
        spec = importlib.util.find_spec("pytest")
        if spec is None or not spec.origin:
            self.skipTest("needs pytest")
        pytest_site = pathlib.Path(spec.origin).parent.parent
        # Real paths throughout: `python -m` puts the real cwd on sys.path,
        # and on macOS the temp directory sits behind a /var symlink.
        root = self.root.resolve()
        pkg, tests_dir = root / "fakepkg", root / "mytests"
        venv = root / "e2e_venv"
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
        )
        venv_python = venv / "bin" / "python"
        self.out.mkdir()
        env = {
            # The outer run's PYTEST_ADDOPTS and the like stay out too.
            **{k: v for k, v in self.env.items() if not k.startswith("PYTEST_")},
            "PYTHONPATH": os.pathsep.join([str(root), str(pytest_site)]),
            "FNREC_PACKAGE": "fakepkg",
            "FNREC_OUT": str(self.out),
            # Entry-point plugins of the outer environment stay out.
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        installed = subprocess.run(
            [str(venv_python), str(_RECORDER_DIR / "install.py")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(pathlib.Path(installed.stdout.strip()), pkg)
        # Tells a step whose plugin never installed from one that ran no pytest.
        self.assertTrue((self.out / "pytest.installed").is_file())
        (tests_dir / "test_fake.py").write_text(
            "import fakepkg\n\n\ndef test_entered():\n"
            "    assert fakepkg.entered() == 1\n",
            encoding="utf-8",
        )
        ran = subprocess.run(
            [
                str(venv_python),
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                str(tests_dir / "test_fake.py"),
            ],
            cwd=root,
            env={
                **env,
                "FNREC_ROOT": installed.stdout.strip(),
                "FNREC_TESTS_ROOT": str(tests_dir),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        texts = {
            p.name: p.read_text(encoding="utf-8") for p in self.out.glob("fn.*.txt")
        }
        records = [text for text in texts.values() if "\tentered\t1\n" in text]
        self.assertEqual(len(records), 1, texts)
        self.assertIn("\ttest_entered\t", records[0])
        self.assertIn("\n#end\t", records[0])
        sessions = list(self.out.glob("pytest.*.jsonl"))
        self.assertEqual(len(sessions), 1, sorted(p.name for p in self.out.iterdir()))
        rows = [
            json.loads(line)
            for line in sessions[0].read_text(encoding="utf-8").splitlines()
        ]
        events = {row["event"]: row for row in rows}
        self.assertEqual(events["collected"]["selected"], 1, rows)
        self.assertEqual(events["session"]["passed"], 1, rows)
        self.assertEqual(events["session"]["exitstatus"], 0, rows)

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
