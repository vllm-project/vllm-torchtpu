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

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from command_stubs import docker_calls as _docker_calls  # noqa: E402
from command_stubs import meta_sets as _meta_sets  # noqa: E402
from command_stubs import read_calls  # noqa: E402
from command_stubs import write_stub as _write_stub  # noqa: E402

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / ".buildkite" / "scripts" / "setup_docker_env.sh"
_IMAGE_REPO = (
    "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/"
    "vllm-torchtpu-ci/vllm-torchtpu"
)

_AGENT_BODY = """
if args[:3] == ["meta-data", "get", "VLLM_COMMIT_HASH"]:
    print({vllm_commit!r})
elif args[:3] == ["meta-data", "get", "TORCHTPU_NIGHTLY_LEG"]:
    meta_leg = {meta_leg!r}
    if meta_leg:
        print(meta_leg)
"""

_DOCKER_BODY = """
# Simulate cleanup_docker.sh / manifest inspect / pull / build / push / rmi.
if args[:1] == ["manifest"]:
    sys.exit({manifest_rc})
if args[:3] == ["buildx", "imagetools", "inspect"]:
    fmt = args[args.index("--format") + 1]
    if "json .Manifest" in fmt:
        if not {base_digest!r}:
            sys.exit(1)
        print(json.dumps({{"digest": {base_digest!r}}}))
    elif "revision" in fmt:
        print({base_revision!r})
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


def _curl_urls(calls: list[dict[str, object]]) -> list[str]:
    return [
        str(c["args"][-1])
        for c in calls
        if c["cmd"] == "curl" and isinstance(c["args"], list)
    ]


# The vLLM ref pinned in pyproject.toml, which an LKG image of this commit has.
_PINNED_VLLM = subprocess.run(
    [
        sys.executable,
        str(_REPO_ROOT / ".buildkite" / "scripts" / "bootstrap.py"),
        "vllm-pin",
    ],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()


class TestSetupDockerEnv(unittest.TestCase):
    """Verify non-canary reuse and single-leg canary overrides."""

    def _run(
        self,
        *,
        target: str = "dev",
        meta_leg: str = "",
        manifest_rc: int = 1,
        extra_env: dict[str, str] | None = None,
        base_digest: str = "",
        base_revision: str = "deadbeef",
        vllm_commit: str = "vllmsha123",
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]]]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            _write_stub(
                bin_dir,
                "buildkite-agent",
                _AGENT_BODY.format(meta_leg=meta_leg, vllm_commit=vllm_commit),
            )
            _write_stub(
                bin_dir,
                "docker",
                _DOCKER_BODY.format(
                    manifest_rc=manifest_rc,
                    base_digest=base_digest,
                    base_revision=base_revision,
                ),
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
            proc = subprocess.run(
                ["bash", str(_SCRIPT), target],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, read_calls(log_path)

    def test_ci_image_prod_is_published_for_the_prod_target_only(self) -> None:
        given = "example.com/vllm-torchtpu-prod@sha256:" + "3" * 64
        proc, calls = self._run(
            target="prod", manifest_rc=0, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(
            _docker_calls(calls, "manifest"), [["manifest", "inspect", given]]
        )
        self.assertEqual(_docker_calls(calls, "build"), [])
        self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG-prod", given)])
        # A missing image stops the build.
        proc, calls = self._run(
            target="prod", manifest_rc=1, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("CI_IMAGE_PROD", proc.stderr)
        self.assertEqual(_meta_sets(calls), [])
        # The dev target ignores it: alone, dev still resolves its own image.
        proc, calls = self._run(
            target="dev", manifest_rc=0, extra_env={"CI_IMAGE_PROD": given}
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(
            _meta_sets(calls), [("CI_IMAGE_TAG", f"{_IMAGE_REPO}:deadbeef-vllmsha123")]
        )
        # With both set, as the triggers do, dev uses CI_IMAGE.
        dev = f"{_IMAGE_REPO}@sha256:{'d' * 64}"
        proc, calls = self._run(
            target="dev",
            manifest_rc=0,
            extra_env={"CI_IMAGE": dev, "CI_IMAGE_PROD": given},
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(_meta_sets(calls), [("CI_IMAGE_TAG", dev)])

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

    def test_cleanup_preserves_bounded_buildkit_cache(self) -> None:
        proc, calls = self._run(target="dev", meta_leg="", manifest_rc=0)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        [prune] = _docker_calls(calls, "builder")
        self.assertEqual(prune[:3], ["builder", "prune", "-f"])
        idx = prune.index("--keep-storage")
        keep = prune[idx + 1]
        self.assertTrue(keep.endswith("GB"), msg=f"unexpected keep-storage: {keep}")
        self.assertGreaterEqual(int(keep[:-2]), 10)

    def test_non_canary_untrusted_builds_never_write_shared_cache(self) -> None:
        cases = [
            ("pr_dev", "dev", "CI_IMAGE_TAG", {"BUILDKITE_PULL_REQUEST": "4878"}),
            (
                "pr_prod",
                "prod",
                "CI_IMAGE_TAG-prod",
                {"BUILDKITE_PULL_REQUEST": "4878"},
            ),
            # Unset BUILDKITE_PULL_REQUEST fails closed even on main.
            ("unset_pr_var", "dev", "CI_IMAGE_TAG", {"BUILDKITE_BRANCH": "main"}),
            # Non-PR feature branch builds (e.g. vllm-torchtpu-dev) never write.
            (
                "feature_branch",
                "dev",
                "CI_IMAGE_TAG",
                {"BUILDKITE_PULL_REQUEST": "false", "BUILDKITE_BRANCH": "feat/test"},
            ),
        ]
        for label, target, expected_key, extra_env in cases:
            suffix = "" if target == "dev" else f"-{target}"
            expected_tag = f"{_IMAGE_REPO}:deadbeef-vllmsha123{suffix}"
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target, meta_leg="", manifest_rc=1, extra_env=extra_env
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [build] = _docker_calls(calls, "build")
                cache_ref = f"{_IMAGE_REPO}:buildcache-{target}"
                self.assertIn("--cache-from", build)
                self.assertIn(f"type=registry,ref={cache_ref}", build)
                self.assertNotIn("--cache-to", build)
                self.assertIn("--push", build)
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
                self.assertEqual(_meta_sets(calls), [(expected_key, expected_tag)])

    def test_non_canary_trusted_build_writes_shared_cache(self) -> None:
        cases = [
            ("main_dev", "dev", "CI_IMAGE_TAG", {"BUILDKITE_BRANCH": "main"}),
            ("main_prod", "prod", "CI_IMAGE_TAG-prod", {"BUILDKITE_BRANCH": "main"}),
            (
                "release_dev",
                "dev",
                "CI_IMAGE_TAG",
                {"BUILDKITE_BRANCH": "releases/v0.34.0"},
            ),
            (
                "merge_queue_dev",
                "dev",
                "CI_IMAGE_TAG",
                {
                    "BUILDKITE_BRANCH": "gh-readonly-queue/main/pr-4878-deadbeef",
                    "BUILDKITE_MERGE_QUEUE_BASE_BRANCH": "main",
                },
            ),
        ]
        for label, target, expected_key, branch_env in cases:
            suffix = "" if target == "dev" else f"-{target}"
            expected_tag = f"{_IMAGE_REPO}:deadbeef-vllmsha123{suffix}"
            with self.subTest(case=label):
                proc, calls = self._run(
                    target=target,
                    meta_leg="",
                    manifest_rc=1,
                    extra_env={"BUILDKITE_PULL_REQUEST": "false", **branch_env},
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                [build] = _docker_calls(calls, "build")
                cache_ref = f"{_IMAGE_REPO}:buildcache-{target}"
                self.assertIn("--cache-from", build)
                self.assertIn(f"type=registry,ref={cache_ref}", build)
                self.assertIn("--cache-to", build)
                self.assertIn(
                    f"type=registry,ref={cache_ref},mode=max,"
                    "image-manifest=true,oci-mediatypes=true",
                    build,
                )
                self.assertIn("--push", build)
                self.assertEqual(_docker_calls(calls, "push"), [])
                self.assertEqual(_docker_calls(calls, "rmi"), [])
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

    def test_base_image_override_layers_the_wheel_over_the_lkg_image(self) -> None:
        lkg_repo = (
            "us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/"
            "vllm-torchtpu/vllm-torchtpu-dev"
        )
        digest = "sha256:" + "ab12" * 16
        delta = f"{_IMAGE_REPO}:base-ab12ab12ab12-torch-tpu_0.2.0.dev20261122_abc"
        for label, override, pinned in (
            ("tag", f"{lkg_repo}:lkg", f"{lkg_repo}@{digest}"),
            ("digest", f"{lkg_repo}@{digest}", f"{lkg_repo}@{digest}"),
            # A registry port is not a tag.
            ("port_no_tag", "localhost:5000/img", f"localhost:5000/img@{digest}"),
            ("port_and_tag", "localhost:5000/img:lkg", f"localhost:5000/img@{digest}"),
        ):
            with self.subTest(case=label):
                proc, calls = self._run(
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": override},
                    base_digest=digest,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                # Even a digest reference is resolved, so a missing one fails;
                # the commit label is then read from the pinned digest, never
                # the mutable tag.
                self.assertEqual(
                    [c[:4] for c in _docker_calls(calls, "buildx")],
                    [
                        ["buildx", "imagetools", "inspect", override],
                        ["buildx", "imagetools", "inspect", pinned],
                    ],
                )
                # The per-commit base is neither pulled nor built.
                self.assertEqual(_docker_calls(calls, "pull"), [])
                [build] = _docker_calls(calls, "build")
                self.assertIn(f"BASE_IMAGE={pinned}", build)
                self.assertEqual(
                    [args[1] for args in _docker_calls(calls, "push")], [delta]
                )
                self.assertEqual(
                    _meta_sets(calls),
                    [
                        ("CI_IMAGE_TAG", delta),
                        ("TORCH_TPU_VERSION", "0.2.0.dev20261122+abc"),
                    ],
                )
                notes = [
                    c["args"][-1]
                    for c in calls
                    if c["cmd"] == "buildkite-agent"
                    and c["args"][:1] == ["annotate"]
                    and "canary-base-image" in c["args"]
                ]
                self.assertEqual(len(notes), 1)
                self.assertIn(pinned, notes[0])

    def test_base_image_override_fails_fast(self) -> None:
        for label, target, meta_leg, digest, err_substr in (
            ("no_leg", "dev", "", "sha256:" + "0" * 64, "not a torch-tpu or tpu-sync"),
            ("missing_image", "dev", "tpu-sync", "", "Could not resolve"),
            ("bad_digest", "dev", "tpu-sync", "latest", "not a sha256 digest"),
            ("with_ci_image", "dev", "tpu-sync", "sha256:" + "0" * 64, "not both"),
            # A misconfigured -prod build stops too, rather than ignoring the
            # override and building in full.
            ("prod_no_leg", "prod", "", "sha256:" + "0" * 64, "not a torch-tpu"),
            (
                "prod_with_ci_image",
                "prod",
                "tpu-sync",
                "sha256:" + "0" * 64,
                "not both",
            ),
        ):
            with self.subTest(case=label):
                extra_env = {"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"}
                if label.endswith("with_ci_image"):
                    extra_env["CI_IMAGE"] = "example.com/ci:tag"
                proc, calls = self._run(
                    target=target,
                    meta_leg=meta_leg,
                    manifest_rc=0,
                    extra_env=extra_env,
                    base_digest=digest,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(err_substr, proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_needs_the_images_commit(self) -> None:
        # The build has to be of the commit the base image was built from, so
        # its pipeline files and the image's code agree.
        for revision, why in (
            ("0ldc0mmit", "was built from commit '0ldc0mmit'"),
            ("", "<no org.opencontainers.image.revision label>"),
        ):
            with self.subTest(revision=revision):
                proc, calls = self._run(
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    base_revision=revision,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(why, proc.stderr)
                self.assertIn("Run the canary at the image's commit", proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_needs_the_pinned_vllm(self) -> None:
        # The image has this commit's pinned vLLM; a build asking for another
        # (VLLM_COMMIT_HASH_OVERRIDE) would credit the pinned one's results to
        # it. Every target stops, so a NIGHTLY=1 -prod build doesn't run in full.
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                proc, calls = self._run(
                    target=target,
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    vllm_commit="0123456789abcdef0123456789abcdef01234567",
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn(f"has the pinned vLLM {_PINNED_VLLM}", proc.stderr)
                self.assertEqual(_docker_calls(calls, "build"), [])
                self.assertEqual(_docker_calls(calls, "push"), [])

    def test_base_image_override_keeps_prod_per_commit(self) -> None:
        # A canary's -prod build (NIGHTLY=1) ignores the override and layers
        # over this commit's own image.
        for target in ("prod",):
            with self.subTest(target=target):
                base = f"{_IMAGE_REPO}:deadbeef-{_PINNED_VLLM}-{target}"
                delta = f"{base}-torch-tpu_0.2.0.dev20261122_abc"
                proc, calls = self._run(
                    target=target,
                    meta_leg="torch-tpu",
                    manifest_rc=0,
                    extra_env={"BASE_IMAGE_OVERRIDE": "example.com/img:lkg"},
                    base_digest="sha256:" + "0" * 64,
                    vllm_commit=_PINNED_VLLM,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(_docker_calls(calls, "buildx"), [])
                [build] = _docker_calls(calls, "build")
                self.assertIn(f"BASE_IMAGE={base}", build)
                self.assertEqual(
                    _meta_sets(calls),
                    [
                        (f"CI_IMAGE_TAG-{target}", delta),
                        ("TORCH_TPU_VERSION", "0.2.0.dev20261122+abc"),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
