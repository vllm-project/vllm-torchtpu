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
"""Tests for build_map.py, which folds a build's recordings into the
diff-aware step -> code map."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DIFF_AWARE = _REPO_ROOT / ".buildkite/scripts/diff_aware"

_spec = importlib.util.spec_from_file_location(
    "build_map", _DIFF_AWARE / "build_map.py"
)
assert _spec is not None and _spec.loader is not None
build_map = importlib.util.module_from_spec(_spec)
# Registered before it runs: its dataclass looks its own module up by name.
sys.modules[_spec.name] = build_map
_spec.loader.exec_module(build_map)

# Where a pod checks the repo out; the map must name files relative to it.
_POD_ROOT = "/workspace/vllm-torchtpu/src/vllm_torchtpu/"
_POD_TESTS = "/workspace/vllm-torchtpu/tests/"
_PIPELINE_TESTS = """\
steps:
  - group: "Unit Tests on TPU"
    steps:
      - label: "Unit Tests - General (PR)"
        key: "unit_tests_general_pr"
      - label: "Unit Tests - General (Nightly)"
        key: "unit_tests_general_nightly"
"""


def _process(
    *,
    functions: list[tuple[str, str]],
    job: int = 0,
    jobs: int | None = None,
    end: bool = True,
    tests_root: bool = True,
    retry: int = 0,
) -> str:
    """One fnrec process file as fnrec.py writes it (tab-separated)."""
    header = [
        "#start",
        "pid=7",
        f"root={_POD_ROOT}",
        "argv='pytest -sv tests/x'",
        f"BUILDKITE_RETRY_COUNT={retry}",
        f"BUILDKITE_PARALLEL_JOB={job if jobs else ''}",
        f"BUILDKITE_PARALLEL_JOB_COUNT={jobs or ''}",
    ]
    lines = ["\t".join(header), "#pkg\tfnrec"]
    if tests_root:
        lines.append(f"#tests\t{_POD_TESTS}")
    lines.append(f"#root\t{_POD_ROOT}\tt=1")
    for filename, qualname in functions:
        lines.append(f"{filename}\t{qualname}\t10")
    lines.append("#lf\t0\t/some/file.py")
    lines.append("#ln\t0\t12")
    if end:
        lines.append("#end\troot=2\tother=0\tlines=1\terrors=0\tlast_error=\tt=2")
    return "\n".join(lines) + "\n"


class BuildMapTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.repo = self.tmp / "repo"
        (self.repo / "src/vllm_torchtpu").mkdir(parents=True)
        (self.repo / "tests").mkdir()
        (self.repo / ".buildkite").mkdir()
        (self.repo / ".buildkite/pipeline_tests.yml").write_text(_PIPELINE_TESTS)
        self.download = self.tmp / "download"
        self._n = 0

    def _write(
        self, step: str, job: int, text: str, pod: str = "", name: str = ""
    ) -> None:
        self._n += 1
        directory = self.download / "diff_aware_recordings/fnrec" / step / str(job)
        if pod:
            directory /= pod
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (name or f"fn.host.nonce{self._n}.{self._n}.txt")).write_text(text)

    def _map(self, outcomes: dict[str, str]) -> dict:
        return build_map.build_map(
            self.download, repo=self.repo, commit="abc123", outcomes=outcomes
        )

    def _row(self, outcomes: dict[str, str], name: str, gen: str = "v7x") -> dict:
        return self._map(outcomes)["generations"][gen][name]

    def test_parallel_step_maps_to_its_pr_step_with_repo_paths(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(
            step,
            0,
            _process(
                jobs=2,
                job=0,
                functions=[
                    (_POD_ROOT + "layers/attention.py", "Attn.forward"),
                    (_POD_TESTS + "layers/test_attention.py", "test_attn"),
                    ("/usr/lib/python3.12/json/__init__.py", "dumps"),
                ],
            ),
        )
        self._write(
            step,
            1,
            _process(
                jobs=2,
                job=1,
                functions=[(_POD_ROOT + "layers/attention.py", "Attn.__init__")],
            ),
        )
        step_map = self._map({step: "passed"})
        self.assertEqual(step_map["version"], build_map.MAP_VERSION)
        self.assertEqual(step_map["commit"], "abc123")
        row = step_map["generations"]["v7x"]["unit_tests_general_pr"]
        self.assertEqual(row["recorded_as"], [step])
        self.assertEqual(
            row["functions"],
            {
                "src/vllm_torchtpu/layers/attention.py": [
                    "Attn.__init__",
                    "Attn.forward",
                ],
                "tests/layers/test_attention.py": ["test_attn"],
            },
        )
        self.assertEqual(row["health"]["jobs_expected"], 2)
        self.assertEqual(row["health"]["jobs_seen"], [0, 1])
        self.assertEqual(row["health"]["thin"], [])
        self.assertTrue(row["healthy"])

    def test_missing_parallel_job_is_thin(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(jobs=3, functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            step, 2, _process(jobs=3, job=2, functions=[(_POD_ROOT + "a.py", "g")])
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertIn("parallel jobs missing: [1]", row["health"]["thin"])
        self.assertFalse(row["healthy"])

    def test_files_without_end_still_count(self) -> None:
        step = "v7x_integration_qwen35_apc_correctness"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(step, 0, _process(end=False, functions=[(_POD_ROOT + "b.py", "g")]))
        row = self._row({step: "passed"}, "integration_qwen35_apc_correctness")
        self.assertEqual(
            sorted(row["functions"]),
            ["src/vllm_torchtpu/a.py", "src/vllm_torchtpu/b.py"],
        )
        self.assertEqual(row["health"]["clean_exits"], 1)
        self.assertTrue(row["healthy"])

    def test_no_clean_exit_at_all_is_thin(self) -> None:
        step = "v7x_integration_qwen35_apc_correctness"
        self._write(step, 0, _process(end=False, functions=[(_POD_ROOT + "a.py", "f")]))
        row = self._row({step: "passed"}, "integration_qwen35_apc_correctness")
        self.assertIn("no process exited cleanly", row["health"]["thin"])

    def test_step_that_did_not_pass_or_has_no_outcome_is_thin(self) -> None:
        failed, unknown = "v7x_integration_a", "v7x_integration_b"
        for step in (failed, unknown):
            self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        steps = self._map({failed: "hard_failed"})["generations"]["v7x"]
        self.assertIn(
            "step outcome hard_failed", steps["integration_a"]["health"]["thin"]
        )
        self.assertIn("step outcome unknown", steps["integration_b"]["health"]["thin"])

    def test_multi_pod_step_needs_every_pod(self) -> None:
        both, one = "v7x_integration_gpc", "v7x_integration_p8d8"
        for pod in ("head", "worker"):
            self._write(
                both, 0, _process(functions=[(_POD_ROOT + "a.py", pod)]), pod=pod
            )
        self._write(one, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]), pod="head")
        steps = self._map({both: "passed", one: "passed"})["generations"]["v7x"]
        self.assertEqual(steps["integration_gpc"]["health"]["pods"], ["head", "worker"])
        self.assertTrue(steps["integration_gpc"]["healthy"])
        self.assertIn(
            "only one pod recorded: head", steps["integration_p8d8"]["health"]["thin"]
        )

    def test_job_missing_a_pod_the_others_have_is_thin(self) -> None:
        step = "v7x_integration_gpc"
        for job, pods in ((0, ("head", "worker")), (1, ("head",))):
            for pod in pods:
                self._write(
                    step,
                    job,
                    _process(jobs=2, job=job, functions=[(_POD_ROOT + "a.py", "f")]),
                    pod=pod,
                )
        row = self._row({step: "passed"}, "integration_gpc")
        self.assertIn("job 1 is missing pods ['worker']", row["health"]["thin"])

    def test_nightly_step_without_a_pr_twin_keeps_its_key(self) -> None:
        step = "v7x_integration_nightly_dsv4_pd_disagg_correctness"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        steps = self._map({step: "passed"})["generations"]["v7x"]
        self.assertIn("integration_nightly_dsv4_pd_disagg_correctness", steps)

    def test_each_tpu_generation_gets_its_own_steps(self) -> None:
        for step in ("v7x_integration_a", "v6e_integration_a", "integration_a"):
            self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        generations = self._map({})["generations"]
        self.assertEqual(sorted(generations), ["", "v6e", "v7x"])
        self.assertEqual(
            generations["v6e"]["integration_a"]["recorded_as"], ["v6e_integration_a"]
        )

    def test_two_recorded_steps_for_one_pr_step_are_merged_and_thin(self) -> None:
        nightly, pr = "v7x_unit_tests_general_nightly", "v7x_unit_tests_general_pr"
        self._write(nightly, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(pr, 0, _process(functions=[(_POD_ROOT + "a.py", "g")]))
        row = self._row({nightly: "passed", pr: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["functions"]["src/vllm_torchtpu/a.py"], ["f", "g"])
        self.assertEqual(sorted(row["recorded_as"]), sorted([nightly, pr]))
        self.assertFalse(row["healthy"])

    def test_pytest_sessions_that_passed_nothing_are_thin(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        rows = [
            {"event": "collected", "selected": 3},
            {"event": "session", "passed": 0, "failed": 0, "errors": 0, "skipped": 3},
        ]
        self._write(
            step,
            0,
            "\n".join(json.dumps(r) for r in rows) + "\n",
            name="pytest.7.jsonl",
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["tests"]["sessions"], 1)
        self.assertIn("no test passed", row["health"]["thin"])

    def test_files_outside_the_repo_layout_are_dropped(self) -> None:
        step = "v7x_integration_a"
        text = _process(functions=[(_POD_ROOT + "a.py", "f")]).replace(
            "vllm_torchtpu/", "other_pkg/"
        )
        self._write(step, 0, text)
        row = self._row({step: "passed"}, "integration_a")
        self.assertEqual(row["functions"], {})
        self.assertIn("recorded no functions", row["health"]["thin"])

    def test_agent_outcomes_leaves_out_what_the_agent_cannot_answer(self) -> None:
        def run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            key = cmd[-1]
            if key == "boom":
                raise OSError("no agent")
            ok = key == "a"
            return subprocess.CompletedProcess(
                cmd, 0 if ok else 1, "passed\n" if ok else "", ""
            )

        self.assertEqual(
            build_map.agent_outcomes(["a", "b", "boom"], run=run), {"a": "passed"}
        )

    def test_main_writes_the_map_or_reports_no_recordings(self) -> None:
        out = self.tmp / "map.json"
        args = [
            str(self.download),
            "--commit",
            "abc",
            "--repo",
            str(self.repo),
            "--out",
            str(out),
        ]
        self.assertEqual(build_map.main(args), 2)
        self.assertFalse(out.exists())
        step = "v7x_integration_a"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        outcomes = self.tmp / "outcomes.json"
        outcomes.write_text(json.dumps({step: "passed"}))
        self.assertEqual(build_map.main([*args, "--outcomes", str(outcomes)]), 0)
        written = json.loads(out.read_text())
        self.assertTrue(written["generations"]["v7x"]["integration_a"]["healthy"])


if __name__ == "__main__":
    unittest.main()
