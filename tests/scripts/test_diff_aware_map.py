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

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import yaml  # pyrefly: ignore[missing-import]

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DIFF_AWARE = _REPO_ROOT / ".buildkite/scripts/diff_aware"
# The modules loading build_map.py adds to sys.modules.
_MODULES = ("build_map", "tpu_generations")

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
    stat_errors: int | None = None,
    retry: int = 0,
) -> str:
    """One fnrec process file as fnrec.py writes it (tab-separated), with a
    running-totals `#stat` line when `stat_errors` is given."""
    header = [
        "#start",
        "pid=7",
        f"root={_POD_ROOT}",
        "argv='pytest -sv tests/x'",
        f"BUILDKITE_RETRY_COUNT={retry}",
        f"BUILDKITE_PARALLEL_JOB={job if jobs else ''}",
        f"BUILDKITE_PARALLEL_JOB_COUNT={jobs or ''}",
    ]
    lines = ["\t".join(header), "#pkg\tfnrec", f"#tests\t{_POD_TESTS}"]
    lines.append(f"#root\t{_POD_ROOT}\tt=1")
    for filename, qualname in functions:
        lines.append(f"{filename}\t{qualname}\t10")
    lines.append("#lf\t0\t/some/file.py")
    lines.append("#ln\t0\t12")
    if stat_errors is not None:
        lines.append(f"#stat\troot=1\tother=0\tlines=1\terrors={stat_errors}\tt=1")
    if end:
        lines.append("#end\troot=2\tother=0\tlines=1\terrors=0\tlast_error=\tt=2")
    return "\n".join(lines) + "\n"


class BuildMapTest(unittest.TestCase):
    bm: Any

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        saved = {name: sys.modules.get(name) for name in _MODULES}

        def restore() -> None:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        cls.addClassCleanup(restore)
        spec = importlib.util.spec_from_file_location(
            "build_map", _DIFF_AWARE / "build_map.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # build_map.py puts .buildkite/scripts on sys.path; keep that here.
        with mock.patch.object(sys, "path", list(sys.path)):
            # Registered before it runs: its dataclass looks its module up.
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        cls.bm = module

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
        # _map() gives each folder without a manifest one listing its files, as
        # record_env.sh does before an upload; tests of manifests turn it off.
        self.seal = True

    def _write(
        self, step: str, job: int, text: str, pod: str = "", name: str = ""
    ) -> None:
        self._n += 1
        directory = self.download / "diff_aware_recordings/fnrec" / step / str(job)
        if pod:
            directory /= pod
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (name or f"fn.host.nonce{self._n}.{self._n}.txt")).write_text(text)

    def _seal(self) -> None:
        base = self.download / "diff_aware_recordings/fnrec"
        if not self.seal or not base.is_dir():
            return
        for folder in sorted({p.parent for p in base.rglob("*") if p.is_file()}):
            names = sorted(p.name for p in folder.iterdir() if p.is_file())
            if not any(n.startswith("manifest.") for n in names):
                # One per retry with recordings here, as each upload writes.
                retries = {
                    self.bm.read_process(folder / n).retry
                    for n in names
                    if n.startswith("fn.")
                } or {0}
                for retry in retries:
                    (folder / f"manifest.{retry}.test.txt").write_text(
                        "".join(f"{n}\n" for n in names)
                    )

    def _map(self, outcomes: dict[str, str]) -> dict:
        self._seal()
        return self.bm.build_map(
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
        self.assertEqual(step_map["version"], self.bm.MAP_VERSION)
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
        self.assertEqual(row["health"]["unmapped_functions"], 1)
        self.assertIn("recorded no functions", row["health"]["thin"])
        self.assertIn(
            "1 recorded function(s) map to no file in this repo", row["health"]["thin"]
        )

    def test_a_function_line_outside_the_repo_makes_a_healthy_step_thin(
        self,
    ) -> None:
        # fnrec writes only package and tests/ functions, so a line that maps
        # to no repo file (here: no #tests header to map tests/ by) is lost
        # data, even when the step's other functions map.
        step = "v7x_integration_a"
        text = _process(
            functions=[
                (_POD_ROOT + "a.py", "f"),
                (_POD_TESTS + "test_a.py", "test_f"),
            ]
        ).replace(f"#tests\t{_POD_TESTS}\n", "")
        self._write(step, 0, text)
        row = self._row({step: "passed"}, "integration_a")
        self.assertEqual(list(row["functions"]), ["src/vllm_torchtpu/a.py"])
        self.assertEqual(
            row["health"]["thin"],
            ["1 recorded function(s) map to no file in this repo"],
        )

    def test_nightly_step_with_no_pr_twin_keeps_its_nightly_key(self) -> None:
        step = "v7x_unit_tests_only_nightly"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        steps = self._map({step: "passed"})["generations"]["v7x"]
        self.assertEqual(list(steps), ["unit_tests_only_nightly"])

    def test_a_missing_pipeline_tests_file_is_an_error(self) -> None:
        (self.repo / ".buildkite/pipeline_tests.yml").unlink()
        self._write(
            "v7x_integration_a", 0, _process(functions=[(_POD_ROOT + "a.py", "f")])
        )
        with self.assertRaises(OSError):
            self._map({})

    def test_a_peer_pod_with_only_the_installed_marker_does_not_count(self) -> None:
        step = "v7x_integration_gpc"
        self._write(
            step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]), pod="head"
        )
        self._write(step, 0, "", pod="worker", name="pytest.installed")
        row = self._row({step: "passed"}, "integration_gpc")
        self.assertEqual(row["health"]["pods"], ["head"])
        self.assertEqual(row["health"]["silent_pods"], ["worker"])
        self.assertIn("only one pod recorded: head", row["health"]["thin"])
        self.assertIn(
            "pods ['worker'] recorded no functions of this repo", row["health"]["thin"]
        )

    def test_a_pod_whose_functions_are_all_outside_the_repo_does_not_count(
        self,
    ) -> None:
        step = "v7x_integration_gpc"
        self._write(
            step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]), pod="head"
        )
        outside = "/usr/lib/python3.12/json/__init__.py"
        self._write(step, 0, _process(functions=[(outside, "dumps")]), pod="worker")
        row = self._row({step: "passed"}, "integration_gpc")
        self.assertEqual(row["health"]["pods"], ["head"])
        self.assertEqual(row["health"]["silent_pods"], ["worker"])
        self.assertIn("only one pod recorded: head", row["health"]["thin"])

    def test_a_silent_pod_among_three_is_thin(self) -> None:
        # Two pods recording still leaves the step thin when a third did not.
        step = "v7x_integration_pd"
        for pod in ("head", "prefill"):
            self._write(
                step, 0, _process(functions=[(_POD_ROOT + "a.py", pod)]), pod=pod
            )
        self._write(step, 0, "", pod="decode", name="pytest.installed")
        row = self._row({step: "passed"}, "integration_pd")
        self.assertEqual(row["health"]["pods"], ["head", "prefill"])
        self.assertEqual(
            row["health"]["thin"],
            ["pods ['decode'] recorded no functions of this repo"],
        )
        self.assertFalse(row["healthy"])

    def test_a_job_with_only_the_installed_marker_does_not_count(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(jobs=2, functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(step, 1, "", name="pytest.installed")
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["jobs_seen"], [0])
        self.assertIn("parallel jobs missing: [1]", row["health"]["thin"])

    def test_a_job_whose_session_selected_no_test_counts(self) -> None:
        # Exit status 5 is pytest's "no tests collected"; 0 also counts.
        for exitstatus in (0, 5):
            with self.subTest(exitstatus=exitstatus):
                self.download = self.tmp / f"download{exitstatus}"
                self._n = 0
                self._check_an_empty_session_counts(exitstatus)

    def _check_an_empty_session_counts(self, exitstatus: int) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(jobs=2, functions=[(_POD_ROOT + "a.py", "f")]))
        rows = [
            {"event": "collected", "selected": 1},
            {"event": "session", "selected": 1, "passed": 1},
        ]
        self._write(
            step, 0, "\n".join(json.dumps(r) for r in rows), name="pytest.1.jsonl"
        )
        empty = {"event": "session", "selected": 0, "passed": 0}
        rows = [
            {"event": "collected", "selected": 0},
            {**empty, "exitstatus": exitstatus},
        ]
        self._write(
            step, 1, "\n".join(json.dumps(r) for r in rows), name="pytest.2.jsonl"
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["jobs_seen"], [0, 1])
        self.assertTrue(row["healthy"], row["health"]["thin"])

    def test_an_empty_session_that_broke_does_not_count_its_job(self) -> None:
        # Selected no test because collection failed: an error, or exit 2.
        for broken in (
            {"errors": 1, "exitstatus": 2},
            {"errors": 0, "exitstatus": 2},
            {"errors": 1, "exitstatus": 5},
        ):
            with self.subTest(**broken):
                self.download = self.tmp / (
                    f"download{broken['errors']}{broken['exitstatus']}"
                )
                step = "v7x_unit_tests_general_nightly"
                self._write(
                    step, 0, _process(jobs=2, functions=[(_POD_ROOT + "a.py", "f")])
                )
                session = {"event": "session", "selected": 0, "passed": 0, **broken}
                self._write(step, 1, json.dumps(session), name="pytest.2.jsonl")
                row = self._row({step: "passed"}, "unit_tests_general_pr")
                self.assertEqual(row["health"]["jobs_seen"], [0])
                self.assertIn("parallel jobs missing: [1]", row["health"]["thin"])

    def test_pytest_sessions_that_never_finished_are_thin(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            step,
            0,
            json.dumps({"event": "collected", "selected": 3}),
            name="pytest.7.jsonl",
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertIn("a pytest session did not finish", row["health"]["thin"])
        self.assertIn("no test passed", row["health"]["thin"])

    def test_one_shard_dying_while_others_pass_is_thin(self) -> None:
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(jobs=2, functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            step, 1, _process(jobs=2, job=1, functions=[(_POD_ROOT + "a.py", "g")])
        )
        passed = [
            {"event": "collected", "selected": 2},
            {"event": "session", "selected": 2, "passed": 2},
        ]
        self._write(
            step, 0, "\n".join(json.dumps(r) for r in passed), name="pytest.1.jsonl"
        )
        self._write(
            step,
            1,
            json.dumps({"event": "collected", "selected": 2}),
            name="pytest.2.jsonl",
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["thin"], ["a pytest session did not finish"])

    def test_a_session_row_in_one_file_does_not_hide_an_unfinished_one(self) -> None:
        # One process wrote only a session row (collection aborted before
        # pytest_collection_finish); another collected and never finished.
        # Step-wide totals would match; each file is checked on its own.
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            step,
            0,
            json.dumps({"event": "session", "selected": 2, "passed": 2}),
            name="pytest.1.jsonl",
        )
        self._write(
            step,
            0,
            json.dumps({"event": "collected", "selected": 2}),
            name="pytest.2.jsonl",
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["tests"]["unfinished_sessions"], 1)
        self.assertIn("a pytest session did not finish", row["health"]["thin"])

    def test_a_process_the_recorder_could_not_start_in_is_thin(self) -> None:
        # An #error file (fnrec found no tool id), or a file with no #start
        # header at all (fnrec opened it and died before writing one).
        for i, text in enumerate(
            (
                "#error\tno_tool_id\ttools=[None]\tt=1\n",
                "",
                f"{_POD_ROOT}b.py\tg\t10\n",
            )
        ):
            with self.subTest(text=text):
                self.download = self.tmp / f"download{i}"
                step = "v7x_integration_a"
                self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
                self._write(step, 0, text)
                row = self._row({step: "passed"}, "integration_a")
                self.assertIn(
                    "the recorder did not start in 1 file(s)", row["health"]["thin"]
                )

    def test_records_the_recorder_lost_are_thin(self) -> None:
        step = "v7x_integration_a"
        text = _process(functions=[(_POD_ROOT + "a.py", "f")]).replace(
            "errors=0", "errors=3"
        )
        self._write(step, 0, text)
        row = self._row({step: "passed"}, "integration_a")
        self.assertIn("the recorder lost 3 record(s)", row["health"]["thin"])

    def test_records_lost_by_a_process_that_never_ended_are_thin(self) -> None:
        # Only its running totals (#stat) tell: it was killed before #end.
        step = "v7x_integration_a"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "b.py", "g")], end=False, stat_errors=2),
        )
        row = self._row({step: "passed"}, "integration_a")
        self.assertIn("the recorder lost 2 record(s)", row["health"]["thin"])

    def test_lost_records_are_running_totals_not_added_up(self) -> None:
        step = "v7x_integration_a"
        text = _process(functions=[(_POD_ROOT + "a.py", "f")], stat_errors=2)
        self._write(
            step, 0, text.replace("errors=0\tlast_error", "errors=3\tlast_error")
        )
        row = self._row({step: "passed"}, "integration_a")
        self.assertEqual(row["health"]["recorder_errors"], 3)

    def test_an_error_line_in_a_started_process_is_thin(self) -> None:
        # Defensive: fnrec writes #error only into an otherwise empty file
        # today, but a started process that reports one is not trusted either.
        step = "v7x_integration_a"
        text = _process(functions=[(_POD_ROOT + "a.py", "f")])
        self._write(step, 0, text + "#error\tset_local_events\tt=3\n")
        row = self._row({step: "passed"}, "integration_a")
        self.assertIn("the recorder did not start in 1 file(s)", row["health"]["thin"])

    def test_retried_jobs_are_listed(self) -> None:
        step = "v7x_integration_a"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "g")], retry=1))
        row = self._row({step: "passed"}, "integration_a")
        self.assertEqual(row["health"]["retries"], [0, 1])

    def test_a_pytest_process_whose_recording_is_missing_is_thin(self) -> None:
        # pytest.7.jsonl says process 7 ran tests, but its fn.*.7.txt never
        # arrived (an upload that stopped part-way); process 1's did.
        step = "v7x_unit_tests_general_nightly"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        rows = [
            {"event": "collected", "selected": 2},
            {"event": "session", "selected": 2, "passed": 2, "exitstatus": 0},
        ]
        self._write(
            step, 0, "\n".join(json.dumps(r) for r in rows), name="pytest.7.jsonl"
        )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["missing_recordings"], 1)
        self.assertEqual(
            row["health"]["thin"],
            ["1 pytest process(es) that selected tests left no recording"],
        )
        # With process 7's recording there, the step is healthy.
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "b.py", "g")]),
            name="fn.host.nonce.7.txt",
        )
        self.assertTrue(self._row({step: "passed"}, "unit_tests_general_pr")["healthy"])

    def test_a_recording_is_matched_only_in_its_own_pod_folder(self) -> None:
        # The worker's pytest process 7 left no recording; the head's process 7
        # (another pod, so another process) does not stand in for it.
        step = "v7x_integration_gpc"
        for pod, name in (("head", "fn.head.n.7.txt"), ("worker", "fn.worker.n.1.txt")):
            self._write(
                step, 0, _process(functions=[(_POD_ROOT + "a.py", pod)]), pod, name
            )
        rows = [
            {"event": "collected", "selected": 2},
            {"event": "session", "selected": 2, "passed": 2, "exitstatus": 0},
        ]
        self._write(
            step,
            0,
            "\n".join(json.dumps(r) for r in rows),
            pod="worker",
            name="pytest.7.jsonl",
        )
        row = self._row({step: "passed"}, "integration_gpc")
        self.assertEqual(row["health"]["pods"], ["head", "worker"])
        self.assertEqual(
            row["health"]["thin"],
            ["1 pytest process(es) that selected tests left no recording"],
        )

    def test_an_upload_is_complete_only_when_every_listed_file_arrived(self) -> None:
        self.seal = False
        step = "v7x_integration_a"
        folder = self.download / "diff_aware_recordings/fnrec" / step / "0"
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "a.py", "f")]),
            name="fn.h.a.1.txt",
        )

        def thin() -> list[str]:
            return self._row({step: "passed"}, "integration_a")["health"]["thin"]

        # No manifest: the upload may have stopped before it.
        self.assertEqual(thin(), ["incomplete uploads in ['0']"])
        # A retried job: retry 0's files all arrived, retry 1's did not.
        (folder / "manifest.0.h.1.1.txt").write_text("fn.h.a.1.txt\n")
        (folder / "manifest.1.h.2.2.txt").write_text("fn.h.b.2.txt\npytest.2.jsonl\n")
        self.assertEqual(thin(), ["incomplete uploads in ['0']"])
        # Once they arrive it is whole; a file no manifest lists (written after
        # its upload started) is fine.
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "b.py", "g")], retry=1),
            name="fn.h.b.2.txt",
        )
        rows = [
            {"event": "collected", "selected": 1},
            {"event": "session", "selected": 1, "passed": 1, "exitstatus": 0},
        ]
        self._write(
            step, 0, "\n".join(json.dumps(r) for r in rows), name="pytest.2.jsonl"
        )
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "c.py", "h")], retry=1),
            name="fn.h.c.3.txt",
        )
        self.assertEqual(thin(), [])

    def test_every_retry_with_recordings_needs_its_own_manifest(self) -> None:
        # Retry 0's upload arrived whole; retry 1's stopped after one of its
        # recordings arrived but before its manifest. Retry 0's manifest does
        # not vouch for retry 1's upload.
        self.seal = False
        step = "v7x_integration_a"
        folder = self.download / "diff_aware_recordings/fnrec" / step / "0"
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "a.py", "f")]),
            name="fn.h.a.1.txt",
        )
        (folder / "manifest.0.h.1.1.txt").write_text("fn.h.a.1.txt\n")
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "b.py", "g")], retry=1),
            name="fn.h.b.2.txt",
        )

        def thin() -> list[str]:
            return self._row({step: "passed"}, "integration_a")["health"]["thin"]

        self.assertEqual(thin(), ["incomplete uploads in ['0']"])
        (folder / "manifest.1.h.2.2.txt").write_text("fn.h.b.2.txt\n")
        self.assertEqual(thin(), [])

    def test_the_retry_rule_applies_to_each_folder_on_its_own(self) -> None:
        # Job 0 was retried and job 1 was not: job 1 needs no retry-1 manifest.
        self.seal = False
        step = "v7x_unit_tests_general_nightly"
        base = self.download / "diff_aware_recordings/fnrec" / step
        for job, retry, name in ((0, 0, "a.1"), (0, 1, "b.2"), (1, 0, "c.3")):
            self._write(
                step,
                job,
                _process(
                    jobs=2, job=job, retry=retry, functions=[(_POD_ROOT + "a.py", "f")]
                ),
                name=f"fn.h.{name}.txt",
            )
            (base / str(job) / f"manifest.{retry}.h.{name}.txt").write_text(
                f"fn.h.{name}.txt\n"
            )
        row = self._row({step: "passed"}, "unit_tests_general_pr")
        self.assertEqual(row["health"]["retries"], [0, 1])
        self.assertEqual(row["health"]["thin"], [])

    def test_a_half_written_manifest_is_not_read(self) -> None:
        # record_env.sh writes manifest.*.txt.tmp and then renames it; a
        # leftover .tmp is neither a manifest nor a list to check.
        self.seal = False
        step = "v7x_integration_a"
        folder = self.download / "diff_aware_recordings/fnrec" / step / "0"
        self._write(
            step,
            0,
            _process(functions=[(_POD_ROOT + "a.py", "f")]),
            name="fn.h.a.1.txt",
        )

        def thin() -> list[str]:
            return self._row({step: "passed"}, "integration_a")["health"]["thin"]

        (folder / "manifest.0.h.2.2.txt.tmp").write_text("fn.h.a.1.txt\n")
        self.assertEqual(thin(), ["incomplete uploads in ['0']"])
        (folder / "manifest.0.h.2.2.txt.tmp").write_text("fn.h.lost.9.txt\n")
        (folder / "manifest.0.h.1.1.txt").write_text("fn.h.a.1.txt\n")
        self.assertEqual(thin(), [])

    def test_an_incomplete_pod_upload_names_its_job_and_pod(self) -> None:
        step = "v7x_integration_gpc"
        self._write(
            step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]), pod="head"
        )
        self._seal()
        self.seal = False
        self._write(
            step, 0, _process(functions=[(_POD_ROOT + "a.py", "g")]), pod="worker"
        )
        row = self._row({step: "passed"}, "integration_gpc")
        self.assertEqual(row["health"]["incomplete_uploads"], ["0/worker"])
        self.assertEqual(row["health"]["thin"], ["incomplete uploads in ['0/worker']"])

    @unittest.skipIf(sys.version_info < (3, 12), "fnrec needs sys.monitoring")
    def test_a_map_from_real_recorder_output(self) -> None:
        # Real fnrec.py output, not _process(): if the recorder drops or renames
        # BUILDKITE_PARALLEL_JOB_COUNT in its header or errors= in #end, this
        # fails instead of a missing shard or lost records reading healthy.
        pkg = self.tmp / "pkgsrc" / "fakepkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            "def entered():\n    return 1\n\n\ndef never_called():\n    return 2\n"
        )
        (self.repo / "src/fakepkg").mkdir()
        step = "v7x_integration_a"
        out = self.download / "diff_aware_recordings/fnrec" / step / "0"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("FNREC_", "BUILDKITE_")) and k != "PYTEST_PLUGINS"
        }
        env.update(
            PYTHONPATH=os.pathsep.join([str(_DIFF_AWARE), str(pkg.parent)]),
            FNREC_PACKAGE="fakepkg",
            FNREC_OUT=str(out),
            FNREC_ROOT=str(pkg),
            BUILDKITE_PARALLEL_JOB="0",
            BUILDKITE_PARALLEL_JOB_COUNT="2",
        )
        subprocess.run(
            [sys.executable, "-c", "import fnrec, fakepkg\nfakepkg.entered()"],
            env=env,
            check=True,
            capture_output=True,
        )
        (record,) = out.glob("fn.*.txt")
        (end,) = [
            line for line in record.read_text().splitlines() if line.startswith("#end")
        ]
        self.assertIn("errors", self.bm._fields(end.split("\t")[1:]))
        row = self._row({step: "passed"}, "integration_a")
        names = row["functions"]["src/fakepkg/__init__.py"]
        self.assertIn("entered", names)
        self.assertNotIn("never_called", names)
        self.assertEqual(row["health"]["jobs_expected"], 2)
        self.assertEqual(row["health"]["recorder_errors"], 0)
        # Every function line real fnrec writes maps to a repo file.
        self.assertEqual(row["health"]["unmapped_functions"], 0)
        self.assertEqual(row["health"]["thin"], ["parallel jobs missing: [1]"])

    def test_merged_rows_keep_only_the_union_and_each_steps_health(self) -> None:
        nightly, pr = "v7x_unit_tests_general_nightly", "v7x_unit_tests_general_pr"
        self._write(nightly, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(pr, 0, _process(functions=[(_POD_ROOT + "b.py", "g")]))
        step_map = self._map({nightly: "passed", pr: "passed"})
        row = step_map["generations"]["v7x"]["unit_tests_general_pr"]
        self.assertEqual(
            sorted(row["functions"]),
            ["src/vllm_torchtpu/a.py", "src/vllm_torchtpu/b.py"],
        )
        self.assertEqual(sorted(row["health"]), ["by_step", "thin"])
        self.assertEqual(row["health"]["by_step"][pr]["processes"], 1)
        # The summary prints a shared row without the per-step counts.
        (line,) = self.bm.summary(step_map)
        self.assertIn("THIN: recorded as several steps", line)

    def test_merged_rows_keep_each_steps_health(self) -> None:
        nightly, pr = "v7x_unit_tests_general_nightly", "v7x_unit_tests_general_pr"
        self._write(nightly, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        self._write(
            nightly,
            0,
            json.dumps({"event": "session", "selected": 2, "passed": 2}),
            name="pytest.1.jsonl",
        )
        self._write(pr, 0, _process(functions=[(_POD_ROOT + "b.py", "g")]))
        self._write(
            pr,
            0,
            json.dumps({"event": "session", "selected": 1, "passed": 1}),
            name="pytest.3.jsonl",
        )
        row = self._row({nightly: "passed", pr: "failed"}, "unit_tests_general_pr")
        health = row["health"]
        self.assertEqual(sorted(health["by_step"]), [nightly, pr])
        self.assertEqual(health["by_step"][nightly]["tests"]["passed"], 2)
        self.assertEqual(health["by_step"][pr]["outcome"], "failed")
        self.assertEqual(
            health["thin"],
            [
                f"{pr}: step outcome failed",
                f"recorded as several steps: {[nightly, pr]}",
            ],
        )
        self.assertFalse(row["healthy"])

    def test_agent_outcomes_leaves_out_what_the_agent_cannot_answer(self) -> None:
        def run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            key = cmd[-1]
            if key == "boom":
                raise OSError("no agent")
            if key == "empty":
                return subprocess.CompletedProcess(cmd, 0, "\n", "")
            ok = key == "a"
            return subprocess.CompletedProcess(
                cmd, 0 if ok else 1, "passed\n" if ok else "", ""
            )

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            outcomes = self.bm.agent_outcomes(["a", "b", "empty", "boom"], run=run)
        self.assertEqual(outcomes, {"a": "passed"})
        self.assertIn("no outcome for b: buildkite-agent exited 1", stderr.getvalue())
        self.assertIn(
            "no outcome for empty: buildkite-agent printed nothing", stderr.getvalue()
        )
        self.assertIn("no outcome for boom: no agent", stderr.getvalue())

    def test_pr_keys_reads_every_step_key_of_the_real_pipeline_tests(self) -> None:
        # pr_keys reads keys without PyYAML; it must find exactly the step keys a
        # YAML parse of the real file finds, or a *_nightly step could silently
        # keep its own key (a key missed) or map to a twin that isn't a step
        # (an extra match).
        def keys(steps: list[Any]) -> set[str]:
            found = set()
            for step in steps:
                if isinstance(step, dict):
                    if isinstance(step.get("key"), str):
                        found.add(step["key"])
                    found |= keys(step.get("steps") or [])
            return found

        doc = yaml.safe_load((_REPO_ROOT / self.bm.TESTS_PIPELINE).read_text())
        expected = keys(doc["steps"])
        self.assertTrue(any(k.endswith("_nightly") for k in expected))
        self.assertEqual(self.bm.pr_keys(_REPO_ROOT), expected)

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
        self.assertEqual(self.bm.main(args), 2)
        self.assertFalse(out.exists())
        step = "v7x_integration_a"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        outcomes = self.tmp / "outcomes.json"
        outcomes.write_text(json.dumps({step: "passed"}))
        self._seal()
        self.assertEqual(self.bm.main([*args, "--outcomes", str(outcomes)]), 0)
        written = json.loads(out.read_text())
        self.assertTrue(written["generations"]["v7x"]["integration_a"]["healthy"])

    def test_main_asks_the_agent_for_outcomes_or_fails_without_pipeline_tests(
        self,
    ) -> None:
        out = self.tmp / "map.json"
        step = "v7x_integration_a"
        self._write(step, 0, _process(functions=[(_POD_ROOT + "a.py", "f")]))
        args = [str(self.download), "--commit", "abc", "--repo", str(self.repo)]
        args += ["--out", str(out), "--outcomes-from-agent"]
        with (
            mock.patch.object(
                self.bm, "agent_outcomes", return_value={step: "passed"}
            ) as asked,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertEqual(self.bm.main(args), 0)
            asked.assert_called_once_with([step])
            (self.repo / ".buildkite/pipeline_tests.yml").unlink()
            self.assertEqual(self.bm.main(args), 1)
        self.assertIn("pipeline_tests.yml", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
