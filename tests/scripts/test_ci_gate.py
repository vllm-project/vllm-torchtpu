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
import re
import sys
import unittest
from unittest import mock

import yaml

_REPO = pathlib.Path(__file__).resolve().parents[2]
_BUILDKITE = _REPO / ".buildkite"
_SCRIPT = _BUILDKITE / "release" / "ci_gate.py"
_spec = importlib.util.spec_from_file_location("ci_gate", _SCRIPT)
ci_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_gate)

SHA = "0" * 40
# A step status name of each kind the gate requires, as GitHub names a v7x
# step (see TestStepNamesFromPipelines for where they come from).
UNIT = "v7x-unit-tests-general-nightly"
HEAVY = "v7x-perf-slash-eval-nightly-general-suite"
LIGHT = "v7x-perf-slash-eval-general-suite"


def _builds(context):
    return f"https://buildkite.com/vllm/{context.removeprefix('buildkite/')}/builds/"


BUILDS = _builds(ci_gate.CONTEXT)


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
    """Which vllm-torchtpu-ci status lists (newest first) vouch for a release."""

    def test_green_nightly_build_passes(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, UNIT, "success"),
            step(10, UNIT, "pending"),
            step(10, HEAVY, "success"),
            step(10, "unit-tests-cpu-pr", "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_needs_unit_tests_and_heavy_perf(self) -> None:
        # A CI_SUITE=perf + NIGHTLY=1 build has no unit tests; a
        # CI_SUITE=default + NIGHTLY=1 build has no heavy perf; a nightly
        # integration step is neither.
        for names, missing in (
            ([HEAVY], ci_gate.UNIT_TESTS),
            ([UNIT], ci_gate.HEAVY_PERF),
            (
                ["v7x-integration-nightly-dsv4-offload-correctness"],
                f"{ci_gate.UNIT_TESTS} and {ci_gate.HEAVY_PERF}",
            ),
            (["v7x-perf-slash-eval-general-suite", UNIT], ci_gate.HEAVY_PERF),
        ):
            with self.subTest(names=names):
                statuses = [build(10, "success")] + [
                    step(10, name, "success") for name in names
                ]
                url, reason = ci_gate.check(SHA, statuses)
                self.assertIsNone(url)
                self.assertIn(f"but {missing} didn't pass", reason)
                self.assertIn("Run it again with NIGHTLY=1 and no CI_SUITE", reason)

    def test_neither_kind_lists_both(self) -> None:
        statuses = [build(10, "success"), step(10, "unit-tests-cpu-pr", "success")]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"but {ci_gate.UNIT_TESTS} and {ci_gate.HEAVY_PERF}", reason)

    def test_failed_nightly_then_green_plain_build_rejected(self) -> None:
        statuses = [
            build(11, "success"),
            step(11, "unit-tests-cpu-pr", "success"),
            step(11, "v7x-unit-tests-general-pr", "success"),
            build(10, "failure"),
            step(10, HEAVY, "failure"),
            step(10, UNIT, "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("didn't pass on v7x", reason)

    def test_pr_steps_only_rejected(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, "unit-tests-cpu-pr", "success"),
            step(10, "v7x-unit-tests-general-pr", "success"),
            step(10, "e2e-pr", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("didn't pass on v7x", reason)

    def test_newest_build_failed_rejected(self) -> None:
        statuses = [
            build(11, "failure"),
            step(11, UNIT, "success"),
            step(11, HEAVY, "success"),
            build(10, "success"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("is failure, not success", reason)

    def test_nightly_step_failed_on_retry_rejected(self) -> None:
        statuses = [
            build(10, "success"),
            step(10, UNIT, "failure"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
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
            step(10, "v6e-perf-slash-eval-nightly-general-suite", "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("didn't pass on v7x", reason)

    def test_v7x_steps_beside_v6e_pass(self) -> None:
        # CI_EXTRAS=tpu-all: both generations' nightly steps; v7x's count.
        statuses = [
            build(10, "success"),
            step(10, "v6e-unit-tests-general-nightly", "success"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_v7x_later_in_the_step_name_rejected(self) -> None:
        # A step named after a label with "v7x-" in it that doesn't start
        # with it, e.g. "Perf/Eval: Nightly general suite (TPU v7x-8)".
        statuses = [
            build(10, "success"),
            step(10, "perf-slash-eval-nightly-general-suite-tpu-v7x-8", "success"),
            step(10, UNIT, "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"but {ci_gate.HEAVY_PERF}", reason)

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
NIGHTLY = "buildkite/vllm-torchtpu-nightly"


class TestCiGateNightlyWorkflows(unittest.TestCase):
    """Functional and performance builds vouch together."""

    def test_green_nightly_aggregator_alone_rejected(self) -> None:
        # Its status checks no steps; its functional and performance builds
        # have to vouch.
        url, reason = ci_gate.check(SHA, [build(7, "success", NIGHTLY)])
        self.assertIsNone(url)
        self.assertIn("no buildkite/vllm-torchtpu-ci build", reason)

    def test_green_functional_and_performance_pass(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        self.assertEqual(
            ci_gate.check(SHA, statuses),
            (f"{_builds(FUNCTIONAL)}3 and {_builds(PERFORMANCE)}5", None),
        )

    def test_functional_needs_a_v7x_unit_test_step(self) -> None:
        # Only on v6e, or only a perf step: neither stands in for the unit tests.
        for name in ("v6e-unit-tests-general-nightly", HEAVY):
            with self.subTest(name=name):
                statuses = [
                    build(5, "success", PERFORMANCE),
                    step(5, HEAVY, "success", PERFORMANCE),
                    build(3, "success", FUNCTIONAL),
                    step(3, name, "success", FUNCTIONAL),
                ]
                url, reason = ci_gate.check(SHA, statuses)
                self.assertIsNone(url)
                self.assertIn(
                    f"{FUNCTIONAL} passed on {SHA}, but {ci_gate.UNIT_TESTS}", reason
                )
                self.assertIn("no buildkite/vllm-torchtpu-ci build", reason)

    def test_performance_needs_a_heavy_perf_step(self) -> None:
        # A unit-test-only performance build can't vouch.
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, UNIT, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(
            f"{PERFORMANCE} passed on {SHA}, but {ci_gate.HEAVY_PERF}", reason
        )

    def test_light_perf_runs_alone_rejected(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, LIGHT, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"only light perf runs of {PERFORMANCE} on {SHA}", reason)

    def test_newer_light_perf_run_skipped(self) -> None:
        # The every-4h light runs don't hide the heavy build before them,
        # whether they passed or failed. Each build also has its older pending
        # statuses, as Buildkite posts them; only the newest one counts.
        for state in ("success", "failure", "pending"):
            with self.subTest(state=state):
                statuses = [
                    build(9, state, PERFORMANCE),
                    step(9, LIGHT, state, PERFORMANCE),
                    build(7, "success", PERFORMANCE),
                    step(7, LIGHT, "success", PERFORMANCE),
                    build(7, "pending", PERFORMANCE),
                    step(7, LIGHT, "pending", PERFORMANCE),
                    build(5, "success", PERFORMANCE),
                    step(5, LIGHT, "success", PERFORMANCE),
                    step(5, HEAVY, "success", PERFORMANCE),
                    build(5, "pending", PERFORMANCE),
                    step(5, LIGHT, "pending", PERFORMANCE),
                    step(5, HEAVY, "pending", PERFORMANCE),
                    build(3, "success", FUNCTIONAL),
                    step(3, UNIT, "success", FUNCTIONAL),
                ]
                self.assertEqual(
                    ci_gate.check(SHA, statuses),
                    (f"{_builds(FUNCTIONAL)}3 and {_builds(PERFORMANCE)}5", None),
                )

    def test_newer_failed_heavy_build_not_skipped(self) -> None:
        statuses = [
            build(9, "failure", PERFORMANCE),
            step(9, LIGHT, "success", PERFORMANCE),
            step(9, HEAVY, "failure", PERFORMANCE),
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"newest {PERFORMANCE} build of {SHA} is failure", reason)

    def test_newer_failed_heavy_build_that_finished_first_not_skipped(self) -> None:
        # Heavy #10 failed before heavy #9 passed, and light #11 posted last:
        # #10 is still the newest heavy build, by build number.
        statuses = [
            build(11, "success", PERFORMANCE),
            step(11, LIGHT, "success", PERFORMANCE),
            build(9, "success", PERFORMANCE),
            step(9, HEAVY, "success", PERFORMANCE),
            build(10, "failure", PERFORMANCE),
            step(10, HEAVY, "failure", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"newest {PERFORMANCE} build of {SHA} is failure", reason)

    def test_build_without_a_number_rejected(self) -> None:
        # The order of the builds rests on their numbers, so a build URL
        # without one fails the gate instead of sorting behind the others.
        statuses = [
            {
                "context": PERFORMANCE,
                "state": "failure",
                "target_url": f"{_builds(PERFORMANCE)}12?tab=jobs",
            },
            build(9, "success", PERFORMANCE),
            step(9, HEAVY, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"can't tell the build number of {PERFORMANCE} build", reason)

    def test_newer_build_without_steps_not_skipped(self) -> None:
        # A build that hasn't posted step statuses yet may be a heavy one.
        statuses = [
            build(9, "pending", PERFORMANCE),
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"newest {PERFORMANCE} build of {SHA} is pending", reason)

    def test_ci_light_perf_run_not_skipped(self) -> None:
        # Only vllm-torchtpu-performance skips light perf runs.
        statuses = [
            build(11, "success"),
            step(11, LIGHT, "success"),
            build(10, "success"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn("didn't pass on v7x", reason)

    def test_failed_performance_rejected(self) -> None:
        statuses = [
            build(5, "failure", PERFORMANCE),
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"newest {PERFORMANCE} build of {SHA} is failure", reason)

    def test_functional_alone_rejected(self) -> None:
        statuses = [
            build(3, "success", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"no {PERFORMANCE} build", reason)

    def test_performance_alone_reports_missing_functional(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
        ]
        url, reason = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)
        self.assertIn(f"no {FUNCTIONAL} build", reason)

    def test_failed_functional_falls_back_to_ci(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
            build(3, "failure", FUNCTIONAL),
            build(10, "success"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_nightly_status_ignored_and_legacy_ci_used(self) -> None:
        statuses = [
            build(7, "failure", NIGHTLY),
            build(10, "success"),
            step(10, UNIT, "success"),
            step(10, HEAVY, "success"),
        ]
        self.assertEqual(ci_gate.check(SHA, statuses), (f"{BUILDS}10", None))

    def test_functional_step_of_another_build_ignored(self) -> None:
        statuses = [
            build(5, "success", PERFORMANCE),
            step(5, HEAVY, "success", PERFORMANCE),
            build(4, "success", FUNCTIONAL),
            build(3, "failure", FUNCTIONAL),
            step(3, UNIT, "success", FUNCTIONAL),
        ]
        url, _ = ci_gate.check(SHA, statuses)
        self.assertIsNone(url)


def _status_name(label):
    """A stamped step label as Buildkite names its GitHub status: its first 50
    characters, lowercase, "/" as "slash", "." as "dot", other runs of
    punctuation as one "-". Checked against real vllm-torchtpu-ci statuses:
    "v7x Perf: Nightly Qwen3.5-397B 1P1D P/D benchmark" posts
    v7x-perf-nightly-qwen3-dot-5-397b-1p1d-p-slash-d-benchmark, and
    "v7x Integration: Nightly dsv4-pd-disagg-correctness" posts
    v7x-integration-nightly-dsv4-pd-disagg-correctnes."""
    name = label[:50].lower().replace("/", " slash ").replace(".", " dot ")
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def _leaf_steps(gens, path):
    """The steps of a pipeline file, stamped for VERIFIED_TPU_GENERATION as
    bootstrap.py uploads them (gens is the tpu_generations module)."""
    steps = yaml.safe_load((_REPO / path).read_text())["steps"]
    gens.stamp_tpu_generation(steps, gens.VERIFIED_TPU_GENERATION)
    pending = list(steps)
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.get("steps") or [])
            if "label" in item and "group" not in item:
                yield item


class TestStepNamesFromPipelines(unittest.TestCase):
    """The gate's step matching agrees with the labels in the pipeline files,
    as bootstrap.py stamps them (tpu_generations.stamp_tpu_generation), so
    renaming a step there fails here rather than changing the gate silently."""

    @classmethod
    def setUpClass(cls) -> None:
        if "tpu_generations" not in sys.modules:
            cls.addClassCleanup(sys.modules.pop, "tpu_generations", None)
        with mock.patch.object(sys, "path", [str(_BUILDKITE / "scripts"), *sys.path]):
            cls.gens = importlib.import_module("tpu_generations")

    def _kinds(self, path):
        for item in _leaf_steps(self.gens, path):
            yield item, ci_gate.step_kind(_status_name(item["label"]))

    def test_nightly_unit_test_steps_count_and_pr_ones_dont(self) -> None:
        nightly = 0
        for item, kind in self._kinds(".buildkite/pipeline_tests.yml"):
            cond = item.get("if", "")
            runs_nightly = 'build.env("NIGHTLY") == "1"' in cond
            with self.subTest(label=item["label"]):
                self.assertEqual(kind, ci_gate.UNIT_TESTS if runs_nightly else None)
            nightly += runs_nightly
        self.assertGreater(nightly, 0)

    def test_heavy_perf_steps_count_and_light_ones_dont(self) -> None:
        heavy = light = 0
        for item, kind in self._kinds(".buildkite/pipeline_perf.yml"):
            gated = "HEAVY_PERF" in item.get("if", "")
            name = _status_name(item["label"])
            with self.subTest(label=item["label"]):
                self.assertEqual(kind, ci_gate.HEAVY_PERF if gated else None)
                if gated:
                    self.assertFalse(ci_gate.is_light_perf(name))
            heavy += gated
            light += ci_gate.is_light_perf(name)
        self.assertGreater(heavy, 0)
        # The light perf run (CI_SUITE=perf) posts steps the gate can skip by.
        self.assertGreater(light, 0)
        self.assertTrue(ci_gate.is_light_perf(LIGHT))


if __name__ == "__main__":
    unittest.main()
