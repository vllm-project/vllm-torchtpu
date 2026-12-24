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
"""Unit tests for .buildkite/scripts/annotate_nightly_failures.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest
from typing import Any

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / ".buildkite"
    / "scripts"
    / "annotate_nightly_failures.py"
)
_spec = importlib.util.spec_from_file_location("annotate_nightly_failures", _SCRIPT)
assert _spec is not None and _spec.loader is not None
anf = importlib.util.module_from_spec(_spec)
# dataclasses resolves the module's string annotations through sys.modules.
sys.modules[_spec.name] = anf
_spec.loader.exec_module(anf)

WEB = "https://buildkite.com/vllm"
API = "https://api.buildkite.com/v2/organizations/vllm/pipelines"
ENV = {
    "BUILDKITE_ORGANIZATION_SLUG": "vllm",
    "BUILDKITE_PIPELINE_SLUG": "vllm-torchtpu-nightly",
    "BUILDKITE_BUILD_NUMBER": "12",
    "BUILDKITE_BUILD_URL": f"{WEB}/vllm-torchtpu-nightly/builds/12",
    "NIGHTLY_READ_BUILDS_TOKEN": "token",
}


def job(name: str, state: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"id-{name}",
        "type": "script",
        "name": name,
        "state": state,
        "web_url": f"{WEB}/child/builds/1#id-{name}",
        **extra,
    }


_STEP_KEYS = {
    "vllm-torchtpu-functional": "qualify_functional",
    "vllm-torchtpu-performance": "qualify_performance",
    "vllm-torchtpu-canary-vllm": "canary_vllm",
    "vllm-torchtpu-canary-torchtpu": "canary_torchtpu",
    "vllm-torchtpu-canary-tpu-sync": "canary_tpu_sync",
    "vllm-torchtpu-release": "nightly_dockerhub",
}


def trigger(label: str, slug: str, number: int | None) -> dict[str, Any]:
    triggered = None
    if number is not None:
        triggered = {
            "id": f"b-{slug}",
            "number": number,
            "url": f"{API}/{slug}/builds/{number}",
            "web_url": f"{WEB}/{slug}/builds/{number}",
        }
    return {
        "id": f"t-{slug}",
        "type": "trigger",
        "step_key": _STEP_KEYS[slug],
        "name": label,
        "state": "passed" if number else "waiting",
        "triggered_build": triggered,
    }


def child(slug: str, number: int, state: str, jobs: list[dict[str, Any]]):
    return {
        "number": number,
        "state": state,
        "web_url": f"{WEB}/{slug}/builds/{number}",
        "pipeline": {"slug": slug},
        "jobs": jobs,
    }


PARENT = {
    "jobs": [
        {"id": "b", "type": "script", "name": "build", "state": "passed"},
        trigger("Functional", "vllm-torchtpu-functional", 3),
        trigger("Performance", "vllm-torchtpu-performance", 5),
        {"id": "w", "type": "waiter"},
        # Uploaded after a promotion; they don't decide qualification, whatever
        # their state, even once started with a build (the vLLM and torch-tpu
        # ones).
        trigger("vLLM canary", "vllm-torchtpu-canary-vllm", 11),
        trigger("torch-tpu canary", "vllm-torchtpu-canary-torchtpu", 9),
        trigger("tpu-sync canary", "vllm-torchtpu-canary-tpu-sync", None),
        trigger("Docker Hub nightly", "vllm-torchtpu-release", None),
    ]
}


class TestAnnotateNightlyFailures(unittest.TestCase):
    def _run(self, responses: dict[str, Any], env=ENV) -> list[tuple[str, str]]:
        posted: list[tuple[str, str]] = []
        rc = anf.main(
            env=env,
            fetch=responses.__getitem__,
            annotate=lambda style, body: posted.append((style, body)),
        )
        self.assertEqual(rc, 0)
        return posted

    def test_failed_jobs_skip_retried_passed_and_split_soft_fails(self) -> None:
        build = child(
            "c",
            1,
            "failed",
            [
                job("unit", "failed", retried=True),
                job("unit", "passed"),
                job("e2e", "timed_out"),
                job("perf", "failed", soft_failed=True),
                job("verify", "expired"),
                job("never-ran", "broken"),
                {"id": "w", "type": "waiter", "state": "failed"},
            ],
        )
        hard, soft = anf.failed_jobs(build)
        self.assertEqual(
            [n for n, _ in hard],
            ["e2e", "verify"],
        )
        self.assertEqual(soft, [("perf", f"{WEB}/child/builds/1#id-perf")])

    def test_annotation_links_every_failed_child_job(self) -> None:
        responses = {
            f"{API}/vllm-torchtpu-nightly/builds/12": PARENT,
            f"{API}/vllm-torchtpu-functional/builds/3": child(
                "vllm-torchtpu-functional",
                3,
                "failed",
                [job("v7x unit tests (Nightly)", "failed"), job("cpu", "passed")],
            ),
            f"{API}/vllm-torchtpu-performance/builds/5": child(
                "vllm-torchtpu-performance", 5, "passed", [job("perf", "passed")]
            ),
        }
        [(style, body)] = self._run(responses)
        self.assertEqual(style, "error")
        self.assertIn("the images were not promoted", body)
        self.assertIn(
            f"#### Functional: failed ([vllm-torchtpu-functional #3]"
            f"({WEB}/vllm-torchtpu-functional/builds/3))",
            body,
        )
        self.assertIn(
            f"- [v7x unit tests (Nightly)]({WEB}/child/builds/1#id-v7x unit tests "
            "(Nightly))",
            body,
        )
        self.assertIn("#### Performance: passed", body)
        self.assertNotIn("[cpu]", body)

    def test_trigger_without_step_key_is_matched_by_pipeline(self) -> None:
        jobs = []
        for entry in PARENT["jobs"]:
            entry = dict(entry)
            entry.pop("step_key", None)
            jobs.append(entry)
        build = {"jobs": jobs}
        children = {
            f"{API}/vllm-torchtpu-functional/builds/3": child(
                "vllm-torchtpu-functional", 3, "passed", []
            ),
            f"{API}/vllm-torchtpu-performance/builds/5": child(
                "vllm-torchtpu-performance", 5, "passed", []
            ),
        }
        results = anf.collect(build, children.__getitem__)
        self.assertEqual(
            [r.pipeline for r in results],
            ["vllm-torchtpu-functional", "vllm-torchtpu-performance"],
        )

    def test_all_passed_is_success(self) -> None:
        responses = {
            f"{API}/vllm-torchtpu-nightly/builds/12": PARENT,
            f"{API}/vllm-torchtpu-functional/builds/3": child(
                "vllm-torchtpu-functional", 3, "passed", []
            ),
            f"{API}/vllm-torchtpu-performance/builds/5": child(
                "vllm-torchtpu-performance",
                5,
                "passed",
                [job("perf", "failed", soft_failed=True)],
            ),
        }
        [(style, body)] = self._run(responses)
        # The waiting canary and Docker Hub triggers don't count.
        self.assertEqual(style, "success")
        self.assertIn("1 soft-failed job(s) (not blocking)", body)
        self.assertNotIn("canary", body)
        self.assertNotIn("Docker Hub", body)

    def test_retried_trigger_uses_latest_attempt(self) -> None:
        old = trigger("Functional", "vllm-torchtpu-functional", 2)
        old["retried"] = True
        parent = {"jobs": [old, trigger("Functional", "vllm-torchtpu-functional", 3)]}
        responses = {
            f"{API}/vllm-torchtpu-nightly/builds/12": parent,
            f"{API}/vllm-torchtpu-functional/builds/3": child(
                "vllm-torchtpu-functional", 3, "passed", []
            ),
        }
        [(style, body)] = self._run(responses)
        self.assertEqual(style, "success")
        self.assertNotIn("#2", body)

    def test_untriggered_child_is_reported(self) -> None:
        parent = {"jobs": [trigger("Functional", "vllm-torchtpu-functional", None)]}
        [(style, body)] = self._run({f"{API}/vllm-torchtpu-nightly/builds/12": parent})
        self.assertEqual(style, "error")
        self.assertIn("#### Functional: waiting", body)

    def test_long_lists_are_capped_across_children(self) -> None:
        cap = anf._MAX_JOBS_LISTED
        first = [job(f"a{i}", "failed") for i in range(cap - 2)]
        second = [job(f"b{i}", "failed") for i in range(7)]
        results = [
            anf.ChildResult(
                name,
                name,
                1,
                "failed",
                "u",
                failed=anf.failed_jobs(child(name, 1, "failed", jobs))[0],
            )
            for name, jobs in (("F", first), ("P", second))
        ]
        style, body = anf.render(results)
        self.assertEqual(style, "error")
        # The cap is shared: the second child gets only the 2 jobs left.
        self.assertIn("- [b1]", body)
        self.assertNotIn("- [b2]", body)
        self.assertIn("- ... and 5 more", body)

    def test_job_names_are_escaped_in_links(self) -> None:
        style, body = anf.render(
            [anf.ChildResult("F", "f", 1, "failed", "u", failed=[("a [b] c", "u#1")])]
        )
        self.assertIn("- [a \\[b\\] c](u#1)", body)

    def test_without_token_points_at_the_tiles(self) -> None:
        env = {k: v for k, v in ENV.items() if k != "NIGHTLY_READ_BUILDS_TOKEN"}
        posted: list[tuple[str, str]] = []
        self.assertEqual(
            anf.main(env=env, annotate=lambda s, b: posted.append((s, b))), 0
        )
        [(style, body)] = posted
        self.assertEqual(style, "warning")
        self.assertIn("No NIGHTLY_READ_BUILDS_TOKEN", body)
        self.assertIn(ENV["BUILDKITE_BUILD_URL"], body)


if __name__ == "__main__":
    unittest.main()
