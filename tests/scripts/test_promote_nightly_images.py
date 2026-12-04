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
"""Unit tests for .buildkite/scripts/promote_nightly_images.sh."""

from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / ".buildkite" / "scripts" / "promote_nightly_images.sh"
_GAR = "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu"
_DIGEST = {t: "sha256:" + c * 64 for t, c in (("ci", "1"), ("dev", "2"), ("prod", "3"))}

_STUB = """#!{python}
import json, os, pathlib, sys
args = sys.argv[1:]
with pathlib.Path(os.environ["TEST_CALL_LOG"]).open("a") as fh:
    fh.write(json.dumps({{"cmd": {cmd!r}, "args": args}}) + "\\n")
{body}
"""

_AGENT = """
meta = json.loads(os.environ["TEST_META"])
if args[:2] == ["meta-data", "get"]:
    print(meta[args[2]])
"""

_DOCKER = """
if args[:3] == ["buildx", "imagetools", "inspect"]:
    fmt = args[args.index("--format") + 1]
    if "Image" in fmt:
        if os.environ.get("TEST_LKG_ERROR"):
            print(os.environ["TEST_LKG_ERROR"], file=sys.stderr)
            sys.exit(1)
        lkg = os.environ.get("TEST_LKG_COMMIT")
        if lkg is None:
            print("ERROR: docker.io/x:lkg: not found", file=sys.stderr)
            sys.exit(1)
        labels = {"org.opencontainers.image.revision": lkg} if lkg else {}
        print(json.dumps({"config": {"Labels": labels}, "rootfs": {}}))
    else:
        print(json.dumps({"digest": os.environ["TEST_HUB_DIGEST"]}))
"""


def _stub(bin_dir: pathlib.Path, cmd: str, body: str) -> None:
    path = bin_dir / cmd
    path.write_text(_STUB.format(python=sys.executable, cmd=cmd, body=body))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        },
    ).stdout.strip()


class TestPromoteNightlyImages(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        self.commits = []
        for i in range(3):
            _git(self.repo, "commit", "-q", "--allow-empty", "-m", f"c{i}")
            self.commits.append(_git(self.repo, "rev-parse", "HEAD"))
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        _stub(self.bin, "buildkite-agent", _AGENT)
        _stub(self.bin, "docker", _DOCKER)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, commit: str, lkg: str | None, **env: str):
        log = self.tmp / "calls.jsonl"
        log.unlink(missing_ok=True)
        meta = {
            "nightly-date": "20261203",
            "nightly-vllm-ref": "f" * 40,
            **{
                f"nightly-candidate-{t}": f"{_GAR}/vllm-torchtpu-{t}@{d}"
                for t, d in _DIGEST.items()
            },
        }
        full_env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.tmp),
            "TEST_CALL_LOG": str(log),
            "TEST_META": json.dumps(meta),
            "TEST_HUB_DIGEST": _DIGEST["dev"],
            "BUILDKITE_COMMIT": commit,
            **env,
        }
        if lkg is not None:
            full_env["TEST_LKG_COMMIT"] = lkg
        proc = subprocess.run(
            ["bash", str(_SCRIPT)],
            cwd=self.repo,
            env=full_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        creates = [
            c["args"]
            for c in calls
            if c["cmd"] == "docker"
            and c["args"][:3] == ["buildx", "imagetools", "create"]
        ]
        metas = [
            tuple(c["args"][2:4])
            for c in calls
            if c["cmd"] == "buildkite-agent" and c["args"][:2] == ["meta-data", "set"]
        ]
        return proc, creates, metas

    @staticmethod
    def _tags(create: list[str]) -> list[str]:
        return [create[i + 1] for i, a in enumerate(create) if a == "--tag"]

    def test_promotes_newer_commit_and_moves_lkg_last(self) -> None:
        for lkg in ("", self.commits[0], self.commits[2]):
            with self.subTest(lkg=lkg):
                proc, creates, metas = self._run(self.commits[2], lkg)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(len(creates), 6)
                for create in creates:
                    self.assertIn("--prefer-index=false", create)
                # Every copy's source is that target's own tested digest.
                for create, target in zip(creates, ("ci", "dev", "prod") * 2):
                    self.assertEqual(
                        create[-1], f"{_GAR}/vllm-torchtpu-{target}@{_DIGEST[target]}"
                    )
                ci_tags = self._tags(creates[0])
                self.assertEqual(
                    ci_tags,
                    [
                        f"{_GAR}/vllm-torchtpu-ci:latest",
                        f"{_GAR}/vllm-torchtpu-ci:nightly-20261203",
                        f"{_GAR}/torchtpu-vllm-ci:latest",
                        f"{_GAR}/torchtpu-vllm-ci:nightly-20261203",
                    ],
                )
                self.assertEqual(
                    [self._tags(c) for c in creates[3:]],
                    [[f"{_GAR}/vllm-torchtpu-{t}:lkg"] for t in ("ci", "dev", "prod")],
                )
                self.assertEqual(metas, [("nightly_date_tag", "nightly-20261203")])

    def test_missing_lkg_image_promotes(self) -> None:
        proc, creates, _ = self._run(self.commits[1], None)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(len(creates), 6)

    def test_unreadable_lkg_fails_instead_of_promoting(self) -> None:
        proc, creates, metas = self._run(
            self.commits[0], None, TEST_LKG_ERROR="ERROR: unauthorized: denied"
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot read", proc.stderr)
        self.assertEqual(creates, [])
        self.assertEqual(metas, [])

    def test_older_commit_is_skipped(self) -> None:
        proc, creates, metas = self._run(self.commits[0], self.commits[2])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("lkg is already the newer", proc.stdout)
        self.assertEqual(creates, [])
        self.assertEqual(metas, [])

    def test_diverged_history_fails(self) -> None:
        _git(self.repo, "checkout", "-q", "--orphan", "other")
        _git(self.repo, "commit", "-q", "--allow-empty", "-m", "orphan")
        orphan = _git(self.repo, "rev-parse", "HEAD")
        proc, creates, _ = self._run(self.commits[2], orphan)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("diverged histories", proc.stderr)
        self.assertEqual(creates, [])

    def test_docker_hub_gets_the_dev_digest(self) -> None:
        proc, creates, _ = self._run(
            self.commits[2],
            "",
            PUBLISH_DOCKERHUB="1",
            DOCKERHUB_REPO="vllm/vllm-torchtpu",
            DOCKERHUB_USERNAME="vllm",
            DOCKERHUB_TOKEN_VLLM_TORCHTPU="secret",
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(len(creates), 7)
        hub = creates[3]
        self.assertEqual(hub[-1], f"{_GAR}/vllm-torchtpu-dev@{_DIGEST['dev']}")
        self.assertEqual(
            self._tags(hub),
            [
                f"docker.io/vllm/vllm-torchtpu:nightly-20261203-{self.commits[2][:7]}-fffffff",
                "docker.io/vllm/vllm-torchtpu:nightly",
            ],
        )

    def test_docker_hub_digest_mismatch_fails_before_lkg(self) -> None:
        proc, creates, metas = self._run(
            self.commits[2],
            "",
            PUBLISH_DOCKERHUB="1",
            DOCKERHUB_REPO="vllm/vllm-torchtpu",
            DOCKERHUB_USERNAME="vllm",
            DOCKERHUB_TOKEN_VLLM_TORCHTPU="secret",
            TEST_HUB_DIGEST="sha256:" + "9" * 64,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not the qualified", proc.stderr)
        self.assertFalse(
            any(t.endswith(":lkg") for c in creates for t in self._tags(c))
        )
        self.assertEqual(metas, [])


if __name__ == "__main__":
    unittest.main()
