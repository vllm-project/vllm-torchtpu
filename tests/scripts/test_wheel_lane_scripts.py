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
"""Unit tests for the scripts of the wheel lane (pipeline_build_wheels.yml).

The lane runs the release's wheel steps on every CI build. What tells it from a
release is tested here: the test version, the two script arguments, the shared
vllm-torchtpu step, verify_built_wheel on a local version, and the smoke test
of the wheels on a TPU (smoke_test_wheels.sh and wheel_smoke.py).
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from typing import Any
from unittest import mock

import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BUILDKITE = _REPO_ROOT / ".buildkite"
_SCRIPTS_DIR = _BUILDKITE / "scripts"
# A full commit SHA for BUILDKITE_COMMIT, which the wheel scripts fall back to
# when their checkout has no .git.
_COMMIT = "0123456789abcdef0123456789abcdef01234567"

_spec = importlib.util.spec_from_file_location(
    "wheel_utils", _SCRIPTS_DIR / "wheel_utils.py"
)
assert _spec is not None and _spec.loader is not None
wheel_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wheel_utils)

# A buildkite-agent that keeps meta-data as files under $STUB_DIR/meta and logs
# each call with the directory it was made from.
_AGENT = """#!/bin/bash
echo "${PWD}: $*" >> "${STUB_DIR}/agent.log"
case "$1 $2" in
    "meta-data exists") [[ -f "${STUB_DIR}/meta/$3" ]] || exit 100 ;;
    "meta-data get") cat "${STUB_DIR}/meta/$3" ;;
    "meta-data set") printf '%s' "$4" > "${STUB_DIR}/meta/$3" ;;
    "artifact download") mkdir -p dist && touch dist/a.whl dist/b.whl ;;
    "annotate "*) cat > /dev/null ;;
esac
"""
# A curl that logs its arguments and answers 404, as PyPI does for a version it
# does not have.
_CURL = """#!/bin/bash
echo "$*" >> "${STUB_DIR}/curl.log"
printf 404
"""
# lib.sh for check_wheels.sh, without the functions that reach the network.
_FAKE_LIB = """
die() { echo "ERROR: $*" >&2; exit 1; }
release_version() { echo 1.2.3; }
install_uv() { echo uv; }
resolve_vllm_torchtpu() {
    printf 'vllm-torchtpu==1.2.3\\nvllm-torchtpu-core==1.2.3\\n' > "$3"
}
"""
# build_vllm_torchtpu.sh that records the version and the vLLM it was given.
_FAKE_BUILD = """
echo "version=$1 vllm=${VLLM_REF_OVERRIDE:-pin}" >> "${STUB_DIR}/build.log"
"""
# A uv whose `venv` makes a venv with a python3 that sees only the venv's own
# packages, and whose `pip install` puts there what $STUB_INSTALL names: the two
# packages and their metadata ("full"), without vllm_torchtpu ("no-core"), with
# another version of vllm-torchtpu-core ("old-core"), or without the vllm
# command ("no-cli"). Each call is logged after the UV_TORCH_BACKEND it ran with.
_UV = """#!/bin/bash
echo "[${UV_TORCH_BACKEND:-}] $*" >> "${STUB_DIR}/uv.log"
case "$1" in
    venv)
        venv="${!#}"
        mkdir -p "${venv}/bin" "${venv}/site"
        printf '#!/bin/bash\\nPYTHONPATH="%s/site" exec "%s" "$@"\\n' \\
            "${venv}" "${STUB_PYTHON}" > "${venv}/bin/python3"
        chmod +x "${venv}/bin/python3"
        ;;
    pip)
        while [[ "$1" != "--python" ]]; do shift; done
        venv="${2%/bin/python}"
        site="${venv}/site"
        core_version=1.2.3
        [[ "${STUB_INSTALL}" == "old-core" ]] && core_version=1.2.2
        mkdir -p "${site}/vllm" "${site}/vllm_torchtpu-1.2.3.dist-info" \\
            "${site}/vllm_torchtpu_core-${core_version}.dist-info"
        touch "${site}/vllm/__init__.py"
        printf 'Metadata-Version: 2.1\\nName: vllm-torchtpu\\nVersion: 1.2.3\\n' \\
            > "${site}/vllm_torchtpu-1.2.3.dist-info/METADATA"
        printf 'Metadata-Version: 2.1\\nName: vllm-torchtpu-core\\nVersion: %s\\n' \\
            "${core_version}" \\
            > "${site}/vllm_torchtpu_core-${core_version}.dist-info/METADATA"
        if [[ "${STUB_INSTALL}" != "no-core" ]]; then
            mkdir -p "${site}/vllm_torchtpu"
            touch "${site}/vllm_torchtpu/__init__.py"
        fi
        if [[ "${STUB_INSTALL}" != "no-cli" ]]; then
            printf '#!/bin/bash\\n' > "${venv}/bin/vllm"
            chmod +x "${venv}/bin/vllm"
        fi
        ;;
esac
"""
# run_benchmarks.sh that records how it was called and writes $STUB_RESULT as
# the one measured result, beside a warmup result with no completed request.
_FAKE_BENCH = """
echo "args=$* pythonpath=${PYTHONPATH-unset} vllm=$(command -v vllm) cwd=${PWD}" \\
    >> "${STUB_DIR}/bench.log"
results="${!#}"
cell="${results}/isl1024_osl1024_c8"
mkdir -p "${results}"
echo '{"completed": 0, "num_prompts": 320}' > "${cell}.warmup1.json"
if [[ -n "${STUB_RESULT:-}" ]]; then
    echo "${STUB_RESULT}" > "${cell}.json"
fi
exit "${STUB_BENCH_EXIT:-0}"
"""


class TestWheelLaneScripts(unittest.TestCase):
    gens: Any

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # As test_tpu_generations.py loads it: taken out of sys.modules
        # afterwards only if this class put it there.
        if "tpu_generations" not in sys.modules:
            cls.addClassCleanup(sys.modules.pop, "tpu_generations", None)
        with mock.patch.object(sys, "path", [str(_SCRIPTS_DIR), *sys.path]):
            cls.gens = importlib.import_module("tpu_generations")

    def setUp(self) -> None:
        self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stub = self.tmp / "stub"
        (self.stub / "bin").mkdir(parents=True)
        (self.stub / "meta").mkdir()
        for name, body in (("buildkite-agent", _AGENT), ("curl", _CURL)):
            path = self.stub / "bin" / name
            path.write_text(body, encoding="utf-8")
            path.chmod(0o755)
        self.elsewhere = self.tmp / "elsewhere"
        self.elsewhere.mkdir()
        self.env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PUBLISH_PYPI", "VLLM_REF_OVERRIDE")
        }
        self.env["PATH"] = f"{self.stub / 'bin'}{os.pathsep}{self.env['PATH']}"
        self.env["STUB_DIR"] = str(self.stub)

    def _bash(
        self, *args: str, cwd: pathlib.Path | None = None, **env: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", *args],
            cwd=cwd or self.elsewhere,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def _meta(self, key: str) -> str:
        return (self.stub / "meta" / key).read_text(encoding="utf-8")

    def _log(self, name: str) -> str:
        path = self.stub / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def _tree(self, real: Sequence[str], fake: Mapping[str, str]) -> pathlib.Path:
        """A directory with copies of the `real` files of .buildkite, and the
        `fake` ones (path to content) in place of the scripts they stand for."""
        root = self.tmp / "checkout"
        for rel in real:
            dest = root / ".buildkite" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(_BUILDKITE / rel, dest)
        for rel, body in fake.items():
            dest = root / ".buildkite" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
        return root

    def test_test_version_is_set_once_from_the_checkouts_commit(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("needs git")
        root = self._tree(["release/lib.sh", "release/set_test_wheel_version.sh"], {})
        git_env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
                + list(args),
                env={**self.env, **git_env},
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "a commit")
        version = f"0.0.0+g{git('rev-parse', 'HEAD')[:12]}"
        script = str(root / ".buildkite/release/set_test_wheel_version.sh")

        # Run from another directory: the version is the script's checkout's.
        done = self._bash(script)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self._meta("release-version"), version)
        # Every later wheel step reads it through release_version, also when
        # lib.sh is sourced from another directory.
        lib = str(root / ".buildkite/release/lib.sh")
        read = self._bash("-c", 'source "$1" && release_version', "_", lib)
        self.assertEqual((read.returncode, read.stdout.strip()), (0, version))
        # A retried step finds its own version and passes.
        self.assertEqual(self._bash(script).returncode, 0)
        self.assertEqual(self._meta("release-version"), version)
        # A release's version (preflight.sh) is never replaced.
        (self.stub / "meta" / "release-version").write_text("1.2.3", encoding="utf-8")
        refused = self._bash(script)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("release-version is already 1.2.3", refused.stderr)
        self.assertEqual(self._meta("release-version"), "1.2.3")

    def test_build_core_wheel_checks_pypi_unless_told_not_to(self) -> None:
        version = "0.0.0+g0123456789ab"
        (self.stub / "meta" / "release-version").write_text(version, encoding="utf-8")
        script = str(_BUILDKITE / "scripts" / "build_core_wheel.sh")
        # PYTHON=false stops the script where it would make its build venv, so
        # nothing is built and nothing is fetched. The script checks which
        # commit it builds from (release_revision) before PyPI. Where the
        # checkout has no .git (the CI image), that is BUILDKITE_COMMIT, so a
        # fixed one keeps the test from depending on the environment.
        venv = "could not create a venv"
        env = {"PYTHON": "false", "BUILDKITE_COMMIT": _COMMIT}

        skipped = self._bash(script, "--skip-pypi-check", **env)
        self.assertIn(venv, skipped.stderr)
        self.assertEqual(self._log("curl.log"), "")

        # Without the argument the check runs, as in a release.
        unset = self._bash(script, **env)
        self.assertIn("PUBLISH_PYPI) is not set", unset.stderr)
        self.assertNotIn(venv, unset.stderr)
        checked = self._bash(script, PUBLISH_PYPI="vllm-torchtpu-core", **env)
        self.assertIn(venv, checked.stderr)
        self.assertIn(f"/pypi/vllm-torchtpu-core/{version}/json", self._log("curl.log"))

        unknown = self._bash(script, "--nope", **env)
        self.assertNotEqual(unknown.returncode, 0)
        self.assertIn("unknown argument '--nope'", unknown.stderr)

    def test_check_wheels_annotates_under_the_given_context(self) -> None:
        # What is under test is the argument and the annotation it names.
        root = self._tree(["release/check_wheels.sh"], {"release/lib.sh": _FAKE_LIB})
        script = str(root / ".buildkite/release/check_wheels.sh")

        self.assertEqual(self._bash(script).returncode, 0)
        self.assertIn(
            "annotate --style info --context release-wheels", self._log("agent.log")
        )
        named = self._bash(script, "--annotation-context", "test-wheels")
        self.assertEqual(named.returncode, 0, named.stderr)
        self.assertIn(
            "annotate --style info --context test-wheels", self._log("agent.log")
        )

        for args, error in (
            (("--annotation-context",), "--annotation-context needs a name"),
            (("--nope",), "unknown argument '--nope'"),
        ):
            with self.subTest(args=args):
                refused = self._bash(script, *args)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn(error, refused.stderr)

    def test_release_and_lane_build_vllm_torchtpu_with_one_script(self) -> None:
        # The shared step: the build's version, vLLM at VLLM_REF_OVERRIDE if
        # the caller set one, and the artifacts uploaded from the repo root.
        root = self._tree(
            ["release/lib.sh", "release/build_vllm_torchtpu_wheel.sh"],
            {"scripts/build_vllm_torchtpu.sh": _FAKE_BUILD},
        )
        (self.stub / "meta" / "release-version").write_text("1.2.3", encoding="utf-8")
        script = str(root / ".buildkite/release/build_vllm_torchtpu_wheel.sh")
        # The tree has no .git: the commit it is built from is Buildkite's.
        done = self._bash(script, BUILDKITE_COMMIT=_COMMIT)
        self.assertEqual(done.returncode, 0, done.stderr)
        overridden = self._bash(
            script, BUILDKITE_COMMIT=_COMMIT, VLLM_REF_OVERRIDE="abc123"
        )
        self.assertEqual(overridden.returncode, 0, overridden.stderr)
        self.assertEqual(
            self._log("build.log").splitlines(),
            ["version=1.2.3 vllm=pin", "version=1.2.3 vllm=abc123"],
        )
        uploads = [
            line
            for line in self._log("agent.log").splitlines()
            if "artifact upload" in line
        ]
        self.assertEqual(
            uploads[:2],
            [
                f"{root}: artifact upload dist/vllm_torchtpu-*.whl",
                f"{root}: artifact upload dist/vllm_torchtpu-*.tar.gz",
            ],
        )

        # Both pipelines call it. The lane alone names a vLLM: the one the CI
        # image is built from. The release builds the pyproject.toml pin.
        def commands(path: str, key: str) -> str:
            doc = yaml.safe_load((_BUILDKITE / path).read_text(encoding="utf-8"))
            steps = [s for s in doc["steps"] if isinstance(s, dict)]
            steps += [g for s in steps for g in s.get("steps", [])]
            (step,) = [s for s in steps if s.get("key") == key]
            return "\n".join(step["commands"])

        call = "bash .buildkite/release/build_vllm_torchtpu_wheel.sh"
        release = commands("release/pipeline.yml", "build_vllm_torchtpu")
        lane = commands("pipeline_build_wheels.yml", "build_vllm_torchtpu_wheel")
        self.assertIn(call, release)
        self.assertNotIn("VLLM_REF_OVERRIDE", release)
        self.assertIn(call, lane)
        self.assertIn(
            'VLLM_REF_OVERRIDE="$$(buildkite-agent meta-data get VLLM_COMMIT_HASH)"',
            lane,
        )

    def _git(self, root: pathlib.Path, *args: str) -> str:
        env = {
            k: v for k, v in self.env.items() if not k.startswith(("GIT_", "BUILDKITE"))
        }
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
            + list(args),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def _release_checkout(
        self, real: Sequence[str], fake: Mapping[str, str]
    ) -> tuple[pathlib.Path, str]:
        """A one-commit repository of `_tree(real, fake)`, at the release
        version preflight.sh would store; returns its root and its HEAD."""
        if shutil.which("git") is None:
            self.skipTest("needs git")
        root = self._tree(real, fake)
        self._git(root, "init", "-q")
        self._git(root, "add", "-A")
        self._git(root, "commit", "-q", "-m", "gated")
        (self.stub / "meta" / "release-version").write_text("1.2.3", encoding="utf-8")
        return root, self._git(root, "rev-parse", "HEAD")

    def _commit_again(self, root: pathlib.Path) -> str:
        """Moves `root` past the commit preflight gated; returns the new HEAD."""
        (root / "later.txt").write_text("later\n", encoding="utf-8")
        self._git(root, "add", "-A")
        self._git(root, "commit", "-q", "-m", "later")
        return self._git(root, "rev-parse", "HEAD")

    def _bash_release(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        """`_bash` with no Buildkite commit, so only the checkout says which
        commit it holds."""
        self.env.pop("BUILDKITE_COMMIT", None)
        return self._bash(*args, **env)

    def test_core_wheel_is_built_from_the_commit_preflight_gated(self) -> None:
        root, gated = self._release_checkout(
            ["release/lib.sh", "scripts/build_core_wheel.sh"], {}
        )
        (self.stub / "meta" / "release-revision").write_text(gated, encoding="utf-8")
        script = str(root / ".buildkite/scripts/build_core_wheel.sh")

        # PYTHON=false stops the script where it would make its build venv:
        # getting there means the commit check passed.
        done = self._bash_release(script, "--skip-pypi-check", PYTHON="false")
        self.assertIn("could not create a venv", done.stderr)
        self.assertIn(f"Commit: {gated}", done.stdout)

    def test_no_core_wheel_is_built_from_a_commit_preflight_did_not_gate(
        self,
    ) -> None:
        root, gated = self._release_checkout(
            ["release/lib.sh", "scripts/build_core_wheel.sh"], {}
        )
        (self.stub / "meta" / "release-revision").write_text(gated, encoding="utf-8")
        later = self._commit_again(root)
        script = str(root / ".buildkite/scripts/build_core_wheel.sh")

        refused = self._bash_release(
            script, PYTHON="false", PUBLISH_PYPI="vllm-torchtpu-core"
        )
        self.assertEqual(refused.returncode, 1)
        self.assertIn(
            f"this step's checkout is at {later}, but preflight gated the release"
            f" on {gated}.",
            refused.stderr,
        )
        # Stopped before PyPI was asked and before the build venv.
        self.assertNotIn("could not create a venv", refused.stderr)
        self.assertEqual(self._log("curl.log"), "")

    def test_vllm_torchtpu_wheel_is_built_from_the_commit_preflight_gated(
        self,
    ) -> None:
        root, gated = self._release_checkout(
            ["release/lib.sh", "release/build_vllm_torchtpu_wheel.sh"],
            {"scripts/build_vllm_torchtpu.sh": _FAKE_BUILD},
        )
        (self.stub / "meta" / "release-revision").write_text(gated, encoding="utf-8")
        script = str(root / ".buildkite/release/build_vllm_torchtpu_wheel.sh")

        done = self._bash_release(script)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(
            self._log("build.log").splitlines(), ["version=1.2.3 vllm=pin"]
        )

    def test_no_vllm_torchtpu_wheel_is_built_from_a_commit_preflight_did_not_gate(
        self,
    ) -> None:
        root, gated = self._release_checkout(
            ["release/lib.sh", "release/build_vllm_torchtpu_wheel.sh"],
            {"scripts/build_vllm_torchtpu.sh": _FAKE_BUILD},
        )
        (self.stub / "meta" / "release-revision").write_text(gated, encoding="utf-8")
        later = self._commit_again(root)
        script = str(root / ".buildkite/release/build_vllm_torchtpu_wheel.sh")

        refused = self._bash_release(script)
        self.assertEqual(refused.returncode, 1)
        self.assertIn(
            f"this step's checkout is at {later}, but preflight gated the release"
            f" on {gated}.",
            refused.stderr,
        )
        self.assertEqual(self._log("build.log"), "")
        self.assertNotIn("artifact upload", self._log("agent.log"))

    def test_verify_built_wheel_takes_a_local_version(self) -> None:
        def verify(file_version: str, expected: str) -> None:
            name = f"dist/vllm_torchtpu_core-{file_version}-py3-none-any.whl"
            with contextlib.redirect_stdout(io.StringIO()):
                wheel_utils.verify_built_wheel(name, expected)

        verify("0.0.0+g0123456789ab", "0.0.0+g0123456789ab")
        with self.assertRaisesRegex(SystemExit, "!= expected version"):
            verify("0.0.0+g0123456789ab", "0.0.0+gba9876543210")
        # Why the test version has a "g": an all-digit local part loses its
        # leading zeros, so the wheel's version is no longer the one asked for.
        with self.assertRaisesRegex(SystemExit, r"0\.0\.0\+123456789 != "):
            verify("0.0.0+000123456789", "0.0.0+000123456789")

    def _smoke(self, **env: str) -> subprocess.CompletedProcess[str]:
        """Run smoke_test_wheels.sh as the CI image does: from a checkout that
        PYTHONPATH names, with a vllm of the image's own on PATH. uv and
        run_benchmarks.sh are stubs."""
        for name, body in (("uv", _UV), ("vllm", "#!/bin/bash\n")):
            path = self.stub / "bin" / name
            path.write_text(body, encoding="utf-8")
            path.chmod(0o755)
        root = self._tree(
            ["release/smoke_test_wheels.sh", "release/wheel_smoke.py"],
            {
                "release/lib.sh": _FAKE_LIB,
                "../scripts/vllm/benchmarking/run_benchmarks.sh": _FAKE_BENCH,
            },
        )
        return self._bash(
            str(root / ".buildkite/release/smoke_test_wheels.sh"),
            cwd=root,
            **{
                "PYTHONPATH": str(root),
                # Not the install guide's backend, which the script must set.
                "UV_TORCH_BACKEND": "other",
                "ARTIFACTS_DIR": "perf_eval_results",
                "STUB_PYTHON": sys.executable,
                "STUB_INSTALL": "full",
                **env,
            },
        )

    def test_smoke_test_serves_the_wheels_from_a_new_venv(self) -> None:
        done = self._smoke(STUB_RESULT='{"completed": 320, "num_prompts": 320}')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(
            "isl1024_osl1024_c8.json: 320 of 320 requests completed", done.stdout
        )
        # The warmup result, with no completed request, is not a measured run.
        self.assertNotIn("warmup1", done.stdout)
        # Once the checks pass, the log names the vllm that serves.
        self.assertRegex(
            done.stdout,
            r"(?m)^vllm serve runs from the venv's wheels: \S+/venv/bin/vllm$",
        )

        # The wheels of the build, installed as the install guide says.
        self.assertIn("artifact download dist/* .", self._log("agent.log"))
        venv, install = self._log("uv.log").splitlines()
        self.assertRegex(venv, r"^\[other\] venv --python 3\.12 \S+/venv$")
        # torch and torchvision from the PyTorch CPU index.
        self.assertRegex(
            install,
            r"^\[cpu\] pip install --no-config --index-url https://pypi\.org/simple "
            r"--python \S+/venv/bin/python --find-links \S+/dist "
            r"vllm-torchtpu==1\.2\.3$",
        )
        # The server runs outside the checkout, without the image's PYTHONPATH
        # and with the venv's vllm, and its results go where the pod uploads.
        root = (self.tmp / "checkout").resolve()
        (bench,) = self._log("bench.log").splitlines()
        self.assertRegex(
            bench,
            rf"^args=--config qwen3-0\.6b-tp1 --results-dir "
            rf"{root}/perf_eval_results/wheel_smoke pythonpath=unset "
            rf"vllm=\S+/venv/bin/vllm cwd=(?!{root})\S+$",
        )

    def test_smoke_test_fails_unless_every_request_completes(self) -> None:
        for env, error in (
            (
                {"STUB_RESULT": '{"completed": 319, "num_prompts": 320}'},
                "isl1024_osl1024_c8.json: not every request completed",
            ),
            ({"STUB_RESULT": '{"completed": 320}'}, "not every request completed"),
            ({}, "no result file"),
        ):
            with self.subTest(env=env):
                failed = self._smoke(**env)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(error, failed.stderr)

        # A failed run_benchmarks.sh fails the step with its exit code, before
        # any result is read. The message is run_benchmarks.sh's own, which the
        # stub does not print, so only the exit code is checked.
        failed = self._smoke(
            STUB_RESULT='{"completed": 320, "num_prompts": 320}', STUB_BENCH_EXIT="3"
        )
        self.assertEqual(failed.returncode, 3)
        self.assertNotIn("requests completed", failed.stdout)

    def test_smoke_test_serves_nothing_unless_the_venv_has_the_wheels(self) -> None:
        for install, error in (
            # The only vllm on PATH is the image's.
            ("no-cli", f"vllm on PATH is '{self.stub}/bin/vllm', not the venv's"),
            ("no-core", "vllm_torchtpu is not installed in the venv"),
            ("old-core", "vllm-torchtpu-core is 1.2.2, not 1.2.3"),
        ):
            with self.subTest(install=install):
                failed = self._smoke(
                    STUB_INSTALL=install,
                    STUB_RESULT='{"completed": 320, "num_prompts": 320}',
                )
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(error, failed.stderr)
                self.assertNotIn("runs from the venv's wheels", failed.stdout)
                self.assertEqual(self._log("bench.log"), "")

    def test_wheel_smoke_usage_for_a_wrong_command_or_argument_count(self) -> None:
        for args in (
            (),
            ("nope",),
            ("check_venv", "venv"),
            ("check_results", "a", "b"),
        ):
            with self.subTest(args=args):
                wrong = subprocess.run(
                    [sys.executable, str(_BUILDKITE / "release/wheel_smoke.py"), *args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(wrong.returncode, 0)
                self.assertTrue(wrong.stderr.startswith("Usage: wheel_smoke.py "))
                self.assertNotIn("Traceback", wrong.stderr)

    def test_lane_smoke_tests_the_wheels_on_a_tpu_after_the_check(self) -> None:
        doc = yaml.safe_load(
            (_BUILDKITE / "pipeline_build_wheels.yml").read_text(encoding="utf-8")
        )
        (group,) = doc["steps"]
        step = group["steps"][-1]
        self.assertEqual(step["key"], "smoke_test_wheels")
        # After the check, and after the image, which the pod runs.
        self.assertEqual(step["depends_on"], ["check_wheels", "build_docker"])
        run = ".buildkite/kubernetes/run.sh"
        self.assertEqual(
            step["commands"], [f"{run} bash .buildkite/release/smoke_test_wheels.sh"]
        )
        # One v7x chip, in a pod of the fleet the TPU lanes run on.
        self.assertEqual(step["agents"], {"queue": "kube"})
        self.assertEqual(
            step["plugins"], [{"kubernetes": {"podTemplate": "tpu-launcher"}}]
        )
        v7x = self.gens.TPU_V7X
        env = step["env"]
        self.assertEqual(env["SHAPE"], v7x.shape_single)
        self.assertEqual(env["TPU_ACCELERATOR_TYPE"], v7x.accelerator_type)
        # The pod uploads the script's results from here.
        self.assertEqual(env["ARTIFACTS_DIR"], "perf_eval_results")
        # The launcher stops the run before Buildkite stops the step, whose
        # timeout also covers the wait for the chip.
        self.assertLess(
            int(env["TPU_MAX_RUNTIME_SECONDS"]), step["timeout_in_minutes"] * 60
        )
        # Only on a build that runs TPU lanes (test_bootstrap.py has the builds).
        self.assertEqual(step["if"], '"${BUILD_RUNS_TPU:-1}" == "1"')
        # The config the script names.
        script = (_BUILDKITE / "release/smoke_test_wheels.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('CONFIG="qwen3-0.6b-tp1"', script)
        config = _REPO_ROOT / "scripts/vllm/benchmarking/configs/qwen3-0.6b-tp1.sh"
        self.assertTrue(config.is_file())


if __name__ == "__main__":
    unittest.main()
