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
"""Unit tests for .buildkite/release/ci_gate.py."""

import importlib
import importlib.util
import pathlib
import sys
import unittest
from unittest import mock

_BUILDKITE = pathlib.Path(__file__).resolve().parents[2] / ".buildkite"
_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / ".buildkite"
    / "release"
    / "ci_gate.py"
)
_spec = importlib.util.spec_from_file_location("ci_gate", _SCRIPT)
ci_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_gate)

SHA = "0" * 40
BUILDS = "https://buildkite.com/vllm/vllm-torchtpu-ci/builds/"


def _builds(context):
    return f"https://buildkite.com/vllm/{context.removeprefix('buildkite/')}/builds/"


def build(number, state, context=ci_gate.CONTEXT):
    return {
        "context": context,
        "state": state,
        "target_url": f"{_builds(context)}{number}",
    }


def step(number, name, state, context=ci_gate.CONTEXT):
    return {
        "context": f"{context}/{name}",
        "state": state,
        "target_url": f"{_builds(context)}{number}#01a15db0-{name}",
    }


class TestCiGate(unittest.TestCase):
    """Which status lists (newest first) vouch for a release."""

    def test_green_nightly_build_passes(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
            step(10, "v7x-unit-tests-general-nightly", "pending"),
            step(10, "unit-tests-cpu-pr", "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_failed_nightly_then_green_plain_build_rejected(self) -> None:
        statuses = [
            build(11, "success"),
            step(11, "unit-tests-cpu-pr", "success"),
            step(11, "v7x-unit-tests-general-pr", "success"),
            build(10, "failure"),
            step(10, "perf-nightly-qwen3", "failure"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("no nightly v7x step ran", reason)

    def test_pr_steps_only_rejected(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, "unit-tests-cpu-pr", "success"),
            step(10, "v7x-unit-tests-general-pr", "success"),
            step(10, "e2e-pr", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("no nightly v7x step ran", reason)

    def test_newest_build_failed_rejected(self) -> None:
        statuses = [
            build(11, "failure"),
            step(11, "v7x-unit-tests-general-nightly", "success"),
            build(10, "success"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("is failure, not success", reason)

    def test_nightly_step_failed_on_retry_rejected(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, "v7x-unit-tests-general-nightly", "failure"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
        ]
        url, _ = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)

    def test_v6e_only_nightly_build_rejected(self) -> None:
        # A green build whose nightly steps ran on CPU and on v6e alone
        # (CI_EXTRAS=tpu-v6e): none on v7x.
        statuses = [
            build(10, "success"),
            step(10, "unit-tests-cpu-nightly", "success"),
            step(10, "v6e-unit-tests-general-nightly", "success"),
            step(10, "v6e-unit-tests-multichip-nightly", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("no nightly v7x step ran", reason)

    def test_v7x_nightly_step_beside_v6e_passes(self) -> None:
        # CI_EXTRAS=tpu-all: both generations' nightly steps; v7x's count.
        statuses = [
            build(10, "success"),
            step(10, "v6e-unit-tests-general-nightly", "success"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_v7x_later_in_the_step_name_rejected(self) -> None:
        # A green perf-only nightly build: its step is named after the label
        # "Perf/Eval: Nightly general suite (TPU v7x-8)", which has "v7x-" in
        # it but does not start with it.
        statuses = [
            build(10, "success"),
            step(10, "perf-slash-eval-nightly-general-suite-tpu-v7x-8", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("no nightly v7x step ran", reason)

    def test_v7x_step_is_the_verified_generation(self) -> None:
        # The nightly report follows VERIFIED_TPU_GENERATION (bootstrap.py
        # verified-key-prefix); this gate has to count that generation's steps.
        if "tpu_generations" not in sys.modules:
            self.addCleanup(sys.modules.pop, "tpu_generations", None)
        with mock.patch.object(sys, "path", [str(_BUILDKITE / "scripts"), *sys.path]):
            gens = importlib.import_module("tpu_generations")
        self.assertEqual(ci_gate.V7X_STEP, f"{gens.VERIFIED_TPU_GENERATION.name}-")

    def test_no_build_rejected(self) -> None:
        url, reason = ci_gate.check(SHA, [])
        self.assertIsNone(url)
        self.assertIn("no buildkite/vllm-torchtpu-ci build", reason)

    def test_other_pipeline_nightly_ignored(self) -> None:
        statuses = [
            build(10, "success"),
            {
                "context": (
                    "buildkite/vllm-torchtpu-canary-torchtpu/unit-tests-general-nightly"
                ),
                "state": "success",
                "target_url": f"{BUILDS}10#x",
            },
            {
                "context": "buildkite/vllm-torchtpu-torchtpu-nightly",
                "state": "success",
                "target_url": f"{BUILDS}10#y",
            },
        ]
        url, _ = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)


FUNCTIONAL = ci_gate.FUNCTIONAL_CONTEXT
PERFORMANCE = ci_gate.PERFORMANCE_CONTEXT
NIGHTLY = ci_gate.NIGHTLY_CONTEXT


class TestCiGateNightlyWorkflows(unittest.TestCase):
    """vllm-torchtpu-nightly, or functional and performance, vouch too."""

    def test_green_nightly_aggregator_passes(self) -> None:
        statuses = [build(7, "success", NIGHTLY)]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{_builds(NIGHTLY)}7", None))

    def test_green_functional_and_performance_pass(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, "v7x-perf-eval-nightly-general-suite", "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, "v7x-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        self.assertEqual(
            ci_gate.check(SHA, statuses),
            (f"{_builds(FUNCTIONAL)}3 and {_builds(PERFORMANCE)}5", None),
        )

    def test_functional_without_nightly_v7x_step_rejected(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, "v7x-perf-eval-nightly-general-suite", "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, "v6e-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"{FUNCTIONAL} passed on {SHA}, but no nightly v7x", reason)
        self.assertIn("no buildkite/vllm-torchtpu-ci build", reason)

    def test_failed_performance_rejected(self) -> None:
        statuses = [
            build(5, "failure", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, "v7x-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"newest {PERFORMANCE} build of {SHA} is failure", reason)

    def test_functional_alone_rejected(self) -> None:
        statuses = [
            build(3, "success", FUNCTIONAL),
            step(3, "v7x-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"no {PERFORMANCE} build", reason)

    def test_performance_without_heavy_v7x_step_rejected(self) -> None:
        # A green but empty (or light-only) performance build can't vouch.
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, "v7x-perf-eval-general-suite", "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, "v7x-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"{PERFORMANCE} passed on {SHA}, but no nightly v7x", reason)

    def test_performance_alone_reports_missing_functional(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, "v7x-perf-eval-nightly-general-suite", "success", PERFORMANCE),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"no {FUNCTIONAL} build", reason)

    def test_failed_nightly_falls_back_to_legacy_ci(self) -> None:
        statuses = [
            build(7, "failure", NIGHTLY),
            build(10, "success"),
            step(10, "v7x-unit-tests-general-nightly", "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_failed_nightly_and_no_ci_rejected(self) -> None:
        url, reason = ci_gate.check(SHA, [build(7, "failure", NIGHTLY)])
        self.assertIsNone(url)
        self.assertIn(f"newest {NIGHTLY} build of {SHA} is failure", reason)
        self.assertIn("no buildkite/vllm-torchtpu-ci build", reason)

    def test_functional_step_of_another_build_ignored(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, "v7x-perf-eval-nightly-general-suite", "success", PERFORMANCE),
            build(4, "success", FUNCTIONAL),
            build(3, "failure", FUNCTIONAL),
            step(3, "v7x-unit-tests-general-nightly", "success", FUNCTIONAL),
        ]
        url, _ = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)


if __name__ == "__main__":
    unittest.main()
