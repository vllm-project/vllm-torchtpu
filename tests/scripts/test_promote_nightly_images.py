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
"""Tests for the nightly promotion scripts: GAR (promote_nightly_images.sh) and
Docker Hub on the release queue (release/promote_nightly_dockerhub.sh)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from command_stubs import (
    agent_calls,
    docker_calls,
    read_calls,
    write_stub,
)
from command_stubs import (  # noqa: E402
    git as _git,
)
from command_stubs import (
    git_env as _git_env,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PROMOTE = _REPO_ROOT / ".buildkite" / "scripts" / "promote_nightly_images.sh"
_DOCKERHUB = _REPO_ROOT / ".buildkite" / "release" / "promote_nightly_dockerhub.sh"
_GAR = "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu"
_DIGEST = {t: "sha256:" + c * 64 for t, c in (("ci", "1"), ("dev", "2"), ("prod", "3"))}
_DEV_REF = f"{_GAR}/vllm-torchtpu-dev@{_DIGEST['dev']}"
_PUBLISH_ENV = "PROMOTED_DEV_IMAGE,NIGHTLY_DATE,NIGHTLY_VLLM_REF,NIGHTLY_COMMIT"

_AGENT = """
meta = json.loads(os.environ.get("TEST_META", "{}"))
if args[:2] == ["meta-data", "get"]:
    print(meta[args[2]])
"""

# imagetools inspect: TEST_LABEL_ERROR fails it; an unset TEST_LABEL_COMMIT
# means the image doesn't exist; otherwise it's the image's revision label. A
# digest reference (the image being copied) has TEST_SRC_COMMIT's label.
_DOCKER = """
if args[:3] == ["buildx", "imagetools", "inspect"]:
    fmt = args[args.index("--format") + 1]
    if "Image" in fmt:
        if os.environ.get("TEST_LABEL_ERROR"):
            print(os.environ["TEST_LABEL_ERROR"], file=sys.stderr)
            sys.exit(1)
        if "@sha256:" in args[3]:
            commit = os.environ.get("TEST_SRC_COMMIT")
        else:
            commit = os.environ.get("TEST_LABEL_COMMIT")
        if commit is None:
            print("ERROR: docker.io/x:lkg: not found", file=sys.stderr)
            sys.exit(1)
        labels = {"org.opencontainers.image.revision": commit} if commit else {}
        print(json.dumps({"config": {"Labels": labels}, "rootfs": {}}))
    else:
        print(json.dumps({"digest": os.environ["TEST_HUB_DIGEST"]}))
"""


def _tags(create: list[str]) -> list[str]:
    return [create[i + 1] for i, a in enumerate(create) if a == "--tag"]


def _creates(calls):
    return [
        c
        for c in docker_calls(calls, "buildx")
        if c[1] == "imagetools" and c[2] == "create"
    ]


class _ScriptTest(unittest.TestCase):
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
        write_stub(self.bin, "buildkite-agent", _AGENT)
        write_stub(self.bin, "docker", _DOCKER)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_script(self, script, commit, label_commit, **env):
        log = self.tmp / "calls.jsonl"
        log.unlink(missing_ok=True)
        full_env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.tmp),
            "TEST_CALL_LOG": str(log),
            "TEST_LOG_ENV": _PUBLISH_ENV,
            "TEST_HUB_DIGEST": _DIGEST["dev"],
            "BUILDKITE_COMMIT": commit,
            **env,
        }
        if label_commit is not None:
            full_env["TEST_LABEL_COMMIT"] = label_commit
        proc = subprocess.run(
            ["bash", str(script)],
            cwd=self.repo,
            env=full_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, read_calls(log)


class TestPromoteNightlyImages(_ScriptTest):
    META = {
        "nightly-date": "20261203",
        "nightly-vllm-ref": "f" * 40,
        **{
            f"nightly-candidate-{t}": f"{_GAR}/vllm-torchtpu-{t}@{d}"
            for t, d in _DIGEST.items()
        },
    }

    def promote(self, commit, lkg, **env):
        meta = {**self.META, "nightly-commit": commit}
        # BUILDKITE_COMMIT reads "HEAD" on a scheduled build; the script uses
        # the SHA build_candidate_images.sh stored.
        return self.run_script(_PROMOTE, "HEAD", lkg, TEST_META=json.dumps(meta), **env)

    def test_promotes_newer_commit_and_moves_dev_lkg_last(self) -> None:
        for lkg in ("", self.commits[0], self.commits[2]):
            with self.subTest(lkg=lkg):
                proc, calls = self.promote(self.commits[2], lkg)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                creates = _creates(calls)
                order = ("ci", "prod", "dev") * 2
                self.assertEqual(len(creates), 6)
                for create, target in zip(creates, order):
                    self.assertIn("--prefer-index=false", create)
                    # Every copy's source is that target's own tested digest.
                    self.assertEqual(
                        create[-1], f"{_GAR}/vllm-torchtpu-{target}@{_DIGEST[target]}"
                    )
                for create, target in zip(creates[:3], order):
                    self.assertEqual(
                        _tags(create),
                        [
                            f"{_GAR}/vllm-torchtpu-{target}:latest",
                            f"{_GAR}/vllm-torchtpu-{target}:nightly-20261203",
                            f"{_GAR}/torchtpu-vllm-{target}:latest",
                            f"{_GAR}/torchtpu-vllm-{target}:nightly-20261203",
                        ],
                    )
                # lkg last, and dev:lkg (the ordering pointer) last of all.
                self.assertEqual(
                    [_tags(c) for c in creates[3:]],
                    [[f"{_GAR}/vllm-torchtpu-{t}:lkg"] for t in ("ci", "prod", "dev")],
                )
                # No Docker Hub here: that's the release queue's job.
                self.assertFalse(any("docker.io" in a for c in creates for a in c))
                [upload] = agent_calls(calls, "pipeline", "upload")
                self.assertTrue(
                    upload["args"][2].endswith("pipeline_nightly_publish.yml")
                )
                self.assertEqual(
                    upload["env"],
                    {
                        "PROMOTED_DEV_IMAGE": _DEV_REF,
                        "NIGHTLY_DATE": "20261203",
                        "NIGHTLY_VLLM_REF": "f" * 40,
                        "NIGHTLY_COMMIT": self.commits[2],
                    },
                )

    def test_missing_lkg_image_promotes(self) -> None:
        proc, calls = self.promote(self.commits[1], None)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(len(_creates(calls)), 6)

    def test_older_commit_is_skipped_and_publishes_nothing(self) -> None:
        proc, calls = self.promote(self.commits[0], self.commits[2])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("lkg is already the newer", proc.stdout)
        self.assertEqual(_creates(calls), [])
        self.assertEqual(agent_calls(calls, "pipeline", "upload"), [])

    def test_unreadable_lkg_fails_instead_of_promoting(self) -> None:
        proc, calls = self.promote(
            self.commits[0], None, TEST_LABEL_ERROR="ERROR: unauthorized: denied"
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("cannot read", proc.stderr)
        self.assertEqual(_creates(calls), [])
        self.assertEqual(agent_calls(calls, "pipeline", "upload"), [])

    def test_shallow_checkout_is_deepened_to_order_commits(self) -> None:
        # A CI checkout is shallow: it has neither an older lkg commit nor a
        # newer one from origin until promote fetches them.
        origin = self.repo
        shallow = self.tmp / "shallow"
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--depth",
                "1",
                "--no-local",
                "--branch",
                _git(origin, "rev-parse", "--abbrev-ref", "HEAD"),
                f"file://{origin}",
                str(shallow),
            ],
            check=True,
            capture_output=True,
            env=_git_env(),
        )
        tip = self.commits[2]
        self.repo = shallow
        self.assertEqual(_git(shallow, "rev-parse", "--is-shallow-repository"), "true")
        # An older lkg, outside the shallow history: promoted after --unshallow.
        proc, calls = self.promote(tip, self.commits[0])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(len(_creates(calls)), 6)
        self.assertEqual(_git(shallow, "rev-parse", "--is-shallow-repository"), "false")
        # A newer lkg that only origin has: fetched, then this run is skipped.
        _git(origin, "commit", "-q", "--allow-empty", "-m", "newer")
        newer = _git(origin, "rev-parse", "HEAD")
        proc, calls = self.promote(tip, newer)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("lkg is already the newer", proc.stdout)
        self.assertEqual(_creates(calls), [])

    def test_diverged_history_fails(self) -> None:
        _git(self.repo, "checkout", "-q", "--orphan", "other")
        _git(self.repo, "commit", "-q", "--allow-empty", "-m", "orphan")
        orphan = _git(self.repo, "rev-parse", "HEAD")
        proc, calls = self.promote(self.commits[2], orphan)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("diverged histories", proc.stderr)
        self.assertEqual(_creates(calls), [])


class TestPromoteNightlyDockerHub(_ScriptTest):
    def push(self, commit, hub_commit, **env):
        # The release build is triggered at the commit it publishes.
        _git(self.repo, "checkout", "-q", "--detach", commit)
        return self.run_script(
            _DOCKERHUB,
            commit,
            hub_commit,
            **{
                "NIGHTLY_DOCKERHUB_IMAGE": _DEV_REF,
                "NIGHTLY_COMMIT": commit,
                "TEST_SRC_COMMIT": commit,
                "BUILDKITE_BRANCH": "main",
                "NIGHTLY_DATE": "20261203",
                "NIGHTLY_VLLM_REF": "f" * 40,
                "DOCKERHUB_TOKEN_VLLM_TORCHTPU": "secret",
                **env,
            },
        )

    def test_copies_the_dev_digest_and_checks_it(self) -> None:
        for hub in (None, "", self.commits[0], self.commits[2]):
            with self.subTest(hub=hub):
                proc, calls = self.push(self.commits[2], hub)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [create] = _creates(calls)
                self.assertEqual(
                    create[-1], f"{_GAR}/vllm-torchtpu-dev@{_DIGEST['dev']}"
                )
                self.assertEqual(
                    _tags(create),
                    [
                        f"docker.io/vllm/vllm-torchtpu:nightly-20261203-{self.commits[2][:7]}-fffffff",
                        "docker.io/vllm/vllm-torchtpu:nightly",
                    ],
                )

    def test_logs_in_with_a_throwaway_docker_config(self) -> None:
        proc, calls = self.push(self.commits[2], None, TEST_LOG_ENV="DOCKER_CONFIG")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        [login] = [c for c in calls if c["args"][:1] == ["login"]]
        config = login["env"]["DOCKER_CONFIG"]
        self.assertTrue(config)
        self.assertNotEqual(config, str(self.tmp / ".docker"))
        # The throwaway config is removed when the script exits.
        self.assertFalse(pathlib.Path(config).exists())
        # Every Docker Hub copy runs under that same config.
        for create in [
            c for c in calls if c["args"][:3] == ["buildx", "imagetools", "create"]
        ]:
            self.assertEqual(create["env"]["DOCKER_CONFIG"], config)

    def test_refuses_another_docker_hub_repo(self) -> None:
        # The release token only ever writes vllm/vllm-torchtpu, whatever the
        # triggering CI build asks for.
        proc, calls = self.push(
            self.commits[2], None, RELEASE_DOCKERHUB_REPO="someone/scratch"
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("vllm/vllm-torchtpu only", proc.stderr)
        self.assertEqual(_creates(calls), [])

    def test_refuses_another_source_registry(self) -> None:
        # Pointing RELEASE_GAR at another registry doesn't make its image ours.
        other = "evil.example.com/vllm-torchtpu"
        proc, calls = self.push(
            self.commits[2],
            None,
            RELEASE_GAR=other,
            NIGHTLY_DOCKERHUB_IMAGE=f"{other}/vllm-torchtpu-dev@{_DIGEST['dev']}",
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("is not a", proc.stderr)
        self.assertIn(_GAR, proc.stderr)
        self.assertEqual(_creates(calls), [])

    def test_refuses_a_commit_other_than_the_checkout(self) -> None:
        # NIGHTLY_COMMIT (and the image label) come from the triggering build;
        # only the checked-out commit was verified to be on main.
        _git(self.repo, "checkout", "-q", "--detach", self.commits[1])
        proc, calls = self.run_script(
            _DOCKERHUB,
            self.commits[2],
            None,
            NIGHTLY_DOCKERHUB_IMAGE=_DEV_REF,
            NIGHTLY_COMMIT=self.commits[2],
            TEST_SRC_COMMIT=self.commits[2],
            BUILDKITE_BRANCH="main",
            NIGHTLY_DATE="20261203",
            NIGHTLY_VLLM_REF="f" * 40,
            DOCKERHUB_TOKEN_VLLM_TORCHTPU="secret",
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("is not this build's commit", proc.stderr)
        self.assertEqual(_creates(calls), [])

    def test_refuses_malformed_date_or_vllm_ref(self) -> None:
        for env, why in (
            ({"NIGHTLY_DATE": "2026-12-03"}, "is not YYYYMMDD"),
            ({"NIGHTLY_VLLM_REF": "v0.34.0; rm -rf /"}, "is not a vLLM ref"),
        ):
            with self.subTest(env=env):
                proc, calls = self.push(self.commits[2], None, **env)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(why, proc.stderr)
                self.assertEqual(_creates(calls), [])

    def test_older_commit_never_moves_nightly_back(self) -> None:
        proc, calls = self.push(self.commits[0], self.commits[2])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("already the newer", proc.stdout)
        self.assertEqual(_creates(calls), [])

    def test_digest_mismatch_fails(self) -> None:
        proc, _ = self.push(self.commits[2], None, TEST_HUB_DIGEST="sha256:" + "9" * 64)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not the qualified", proc.stderr)

    def test_copies_only_our_dev_digest(self) -> None:
        for src in (
            f"{_GAR}/vllm-torchtpu-dev:lkg",
            f"{_GAR}/vllm-torchtpu-prod@{_DIGEST['prod']}",
            f"docker.io/someone/else@{_DIGEST['dev']}",
        ):
            with self.subTest(src=src):
                proc, calls = self.push(
                    self.commits[2], None, NIGHTLY_DOCKERHUB_IMAGE=src
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("vllm-torchtpu-dev digest reference", proc.stderr)
                self.assertEqual(_creates(calls), [])

    def test_source_must_be_built_from_the_commit(self) -> None:
        proc, calls = self.push(self.commits[2], None, TEST_SRC_COMMIT=self.commits[1])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not NIGHTLY_COMMIT", proc.stderr)
        self.assertEqual(_creates(calls), [])

    def test_main_only(self) -> None:
        for branch in ("releases/v0.32.0", ""):
            with self.subTest(branch=branch):
                proc, calls = self.push(self.commits[2], None, BUILDKITE_BRANCH=branch)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("from main only", proc.stderr)
                self.assertEqual(_creates(calls), [])

    def test_diverged_history_fails_closed(self) -> None:
        _git(self.repo, "checkout", "-q", "--orphan", "other")
        _git(self.repo, "commit", "-q", "--allow-empty", "-m", "orphan")
        orphan = _git(self.repo, "rev-parse", "HEAD")
        proc, calls = self.push(self.commits[2], orphan)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("diverged histories", proc.stderr)
        self.assertEqual(_creates(calls), [])


class TestReleaseLibBuildAndPush(unittest.TestCase):
    """build_and_push runs inside $(...), where set -e is off: a failed build
    or push must still stop the caller."""

    def run_lib(self, build_rc: int, push_rc: int):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            write_stub(
                bin_dir,
                "docker",
                f"""
if args[:1] == ["push"]:
    sys.exit({push_rc})
if args[:1] == ["inspect"]:
    print("example.com/x@sha256:" + "4" * 64)
""",
            )
            build = tmp_path / "docker" / "build_image.sh"
            build.parent.mkdir()
            build.write_text(f"#!/bin/bash\nexit {build_rc}\n")
            build.chmod(0o755)
            log = tmp_path / "calls.jsonl"
            script = (
                "set -euo pipefail\n"
                f'source "{_REPO_ROOT}/.buildkite/release/lib.sh"\n'
                'ref="$(build_and_push ci example.com/x:1)"\n'
                'echo "ref=${ref}"\n'
            )
            proc = subprocess.run(
                ["bash", "-c", script],
                cwd=tmp_path,
                env={
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "HOME": str(tmp_path),
                    "TEST_CALL_LOG": str(log),
                },
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, read_calls(log)

    def test_success_prints_the_digest_reference(self) -> None:
        proc, _ = self.run_lib(0, 0)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ref=example.com/x@sha256:", proc.stdout)

    def test_failed_build_stops_before_the_push(self) -> None:
        proc, calls = self.run_lib(1, 0)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("building example.com/x:1 failed", proc.stderr)
        self.assertEqual(docker_calls(calls, "push"), [])
        self.assertNotIn("ref=", proc.stdout)

    def test_failed_push_stops(self) -> None:
        proc, _ = self.run_lib(0, 1)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("pushing example.com/x:1 failed", proc.stderr)
        self.assertNotIn("ref=", proc.stdout)


if __name__ == "__main__":
    unittest.main()
