#!/usr/bin/env python3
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
"""Build diff-aware selection's step -> code map from one build's recordings.

The recording layout, the map and its health rules are described in
.buildkite/README.md ("Building the step → code map").

    python3 build_map.py DOWNLOAD_DIR --commit SHA --outcomes-from-agent \
        --out diff_aware_map.json

Stdlib only, like bootstrap.py: it runs on the cpu queue.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import tpu_generations  # noqa: E402

MAP_VERSION = 1
# Where record_env.sh uploads, relative to the download directory.
RECORDINGS_DIR = pathlib.PurePosixPath("diff_aware_recordings/fnrec")
# record_env.sh lists a folder's files in one of these before each upload.
_MANIFEST_PREFIX = "manifest."
# The file whose PR steps a Nightly step can stand for (see pr_name).
TESTS_PIPELINE = ".buildkite/pipeline_tests.yml"
_KEY_RE = re.compile(r"""^[ \t-]*key:[ \t]*["']?([A-Za-z0-9_-]+)""", re.MULTILINE)
_NIGHTLY_SUFFIX = "_nightly"
_PR_SUFFIX = "_pr"
# The build this map came from, as Buildkite names it.
_BUILD_ENV = (
    "BUILDKITE_PIPELINE_SLUG",
    "BUILDKITE_BUILD_NUMBER",
    "BUILDKITE_BUILD_URL",
)


def _fields(parts: Iterable[str]) -> dict[str, str]:
    return dict(p.split("=", 1) for p in parts if "=" in p)


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value else None
    except ValueError:
        return None


@dataclass
class Process:
    """One fnrec process file (fnrec.py writes one per process)."""

    header: dict[str, str] = field(default_factory=dict)
    root: str = ""
    tests_root: str = ""
    functions: list[tuple[str, str]] = field(default_factory=list)
    clean_exit: bool = False
    errors: int = 0
    # `#error` lines: fnrec writes one, and nothing else, when it cannot start.
    error_lines: int = 0

    @property
    def failed(self) -> bool:
        """The recorder says it never ran here: an `#error` or no header."""
        return bool(self.error_lines) or not self.header

    @property
    def job_count(self) -> int | None:
        return _int(self.header.get("BUILDKITE_PARALLEL_JOB_COUNT"))

    @property
    def retry(self) -> int:
        return _int(self.header.get("BUILDKITE_RETRY_COUNT")) or 0


def read_process(path: pathlib.Path) -> Process:
    """Read one process file to its end.

    A file without `#end` is read like any other: fnrec writes each record as
    it happens, and a process that was killed rather than exiting (a torn-down
    peer pod, a worker stopped at shutdown) simply never wrote that last line.
    """
    proc = Process()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        tag = parts[0]
        if tag == "#start":
            proc.header = _fields(parts[1:])
            proc.root = proc.root or proc.header.get("root", "")
        elif tag == "#root" and len(parts) > 1 and parts[1]:
            proc.root = parts[1]
        elif tag == "#tests" and len(parts) > 1 and parts[1]:
            proc.tests_root = parts[1]
        elif tag in ("#stat", "#end"):
            # Running totals, so the last one counts, not their sum.
            proc.errors = max(proc.errors, _int(_fields(parts[1:]).get("errors")) or 0)
            proc.clean_exit = proc.clean_exit or tag == "#end"
        elif tag == "#error":
            proc.error_lines += 1
        elif not tag.startswith("#") and len(parts) == 3:
            proc.functions.append((parts[0], parts[1]))
    return proc


class RepoPaths:
    """Turn a recorded absolute filename into a path in this checkout.

    The package directory is found in the checkout by the recorded root's
    name (`src/<name>` or `<name>`), and tests/ by the recorded tests root's
    name, so the map names files the way a PR diff does wherever the
    recording ran.
    """

    def __init__(self, repo: pathlib.Path) -> None:
        self._repo = repo
        self._dirs: dict[str, str | None] = {}

    def _in_repo(
        self, recorded_root: str, candidates: Callable[[str], Iterable[str]]
    ) -> str | None:
        name = pathlib.PurePosixPath(recorded_root.rstrip("/")).name
        if name not in self._dirs:
            self._dirs[name] = next(
                (c for c in candidates(name) if (self._repo / c).is_dir()), None
            )
        return self._dirs[name]

    def repo_path(self, filename: str, proc: Process) -> str | None:
        for recorded, candidates in (
            (proc.root, lambda n: (f"src/{n}", n)),
            (proc.tests_root, lambda n: (n,)),
        ):
            base = recorded if recorded.endswith("/") else recorded + "/"
            if recorded and filename.startswith(base):
                directory = self._in_repo(base, candidates)
                if directory is None:
                    return None
                return f"{directory}/{filename[len(base) :]}"
        return None


def collect(
    download: pathlib.Path,
) -> dict[str, dict[str, dict[str, list[pathlib.Path]]]]:
    """step key -> parallel job -> pod ("" for a single-pod step) -> files."""
    base = download / RECORDINGS_DIR
    steps: dict[str, dict[str, dict[str, list[pathlib.Path]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    if not base.is_dir():
        return {}
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).parts
        if len(rel) not in (3, 4):
            continue
        pod = rel[2] if len(rel) == 4 else ""
        steps[rel[0]][rel[1]][pod].append(path)
    return steps


def upload_complete(files: list[pathlib.Path], retries: set[int]) -> bool:
    """Whether one job or pod folder arrived whole: every retry with
    recordings here (`retries`) left a manifest, and every file the manifests
    list is there. Files no manifest lists are fine: processes may still write
    while an upload runs."""
    present = {path.name for path in files}
    manifests = [
        path
        for path in files
        if path.name.startswith(_MANIFEST_PREFIX) and path.suffix == ".txt"
    ]
    # manifest.<retry>.<host>.<pid>.<random>.txt. A retry field that doesn't
    # parse is None, which vouches for no retry.
    manifest_retries = {_int(path.name.split(".")[1]) for path in manifests}
    listed = {
        name
        for path in manifests
        for name in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if name
    }
    return bool(manifests) and retries <= manifest_retries and listed <= present


def _read_pytest(path: pathlib.Path, totals: dict[str, int]) -> tuple[int, bool]:
    """Add one pytest.<pid>.jsonl's rows to `totals` (with its unfinished
    sessions as `unfinished_sessions`); return how many of its sessions finished
    cleanly having selected no test, and whether any selected a test."""
    empty = collected = finished = 0
    selected = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("selected"), int) and row["selected"] > 0:
            selected = True
        if row.get("event") == "collected":
            totals["collected_sessions"] += 1
            collected += 1
        elif row.get("event") == "session":
            totals["sessions"] += 1
            finished += 1
            empty += (
                row.get("selected") == 0
                and not row.get("errors")
                and row.get("exitstatus") in (0, 5)
            )
            for key in ("passed", "failed", "errors", "skipped"):
                if isinstance(row.get(key), int):
                    totals[key] += row[key]
    if collected > finished:
        totals["unfinished_sessions"] += collected - finished
    return empty, selected


def build_step(
    jobs: Mapping[str, Mapping[str, list[pathlib.Path]]],
    paths: RepoPaths,
    outcome: str | None,
) -> dict[str, Any]:
    """One step's row: its functions and its health. Which pods and jobs
    count is in .buildkite/README.md ("Building the step → code map")."""
    functions: dict[str, set[str]] = defaultdict(set)
    tests: dict[str, int] = defaultdict(int)
    expected_jobs = 1
    pods_by_job: dict[int, list[str]] = {}
    processes = clean_exits = recorder_errors = recorder_failures = 0
    missing_recordings = 0
    incomplete_uploads: list[str] = []
    retries: set[int] = set()
    pod_folders: set[str] = set()
    for job, pods in jobs.items():
        job_index = _int(job)
        if job_index is None:
            continue
        job_ran = False
        recorded_pods = []
        for pod, files in pods.items():
            if pod:
                pod_folders.add(pod)
            pod_recorded = False
            folder_retries: set[int] = set()
            # pytest processes that selected tests, and processes with a
            # recording, by pid: a pytest process with no recording of its own
            # was lost.
            tested_pids: set[str] = set()
            recorded_pids: set[str] = set()
            for path in files:
                if path.name.startswith("pytest.") and path.suffix == ".jsonl":
                    empty, selected = _read_pytest(path, tests)
                    job_ran = empty > 0 or job_ran
                    if selected:
                        tested_pids.add(path.name.split(".")[1])
                if not (path.name.startswith("fn.") and path.suffix == ".txt"):
                    continue
                recorded_pids.add(path.name.split(".")[-2])
                proc = read_process(path)
                processes += 1
                clean_exits += proc.clean_exit
                recorder_errors += proc.errors
                recorder_failures += proc.failed
                retries.add(proc.retry)
                folder_retries.add(proc.retry)
                if proc.job_count:
                    expected_jobs = max(expected_jobs, proc.job_count)
                for filename, qualname in proc.functions:
                    repo_path = paths.repo_path(filename, proc)
                    if repo_path is not None:
                        functions[repo_path].add(qualname)
                        pod_recorded = True
            missing_recordings += len(tested_pids - recorded_pids)
            if not upload_complete(files, folder_retries):
                incomplete_uploads.append(f"{job}/{pod}" if pod else job)
            if pod_recorded:
                job_ran = True
                if pod:
                    recorded_pods.append(pod)
        if job_ran:
            pods_by_job[job_index] = sorted(recorded_pods)

    all_pods = sorted({p for pods in pods_by_job.values() for p in pods})
    health: dict[str, Any] = {
        "outcome": outcome,
        "jobs_expected": expected_jobs,
        "jobs_seen": sorted(pods_by_job),
        "pods": all_pods,
        # Pods that uploaded files but recorded no function of this repo.
        "silent_pods": sorted(pod_folders - set(all_pods)),
        "processes": processes,
        "clean_exits": clean_exits,
        "recorder_errors": recorder_errors,
        "recorder_failures": recorder_failures,
        "missing_recordings": missing_recordings,
        "incomplete_uploads": sorted(incomplete_uploads),
        "retries": sorted(retries),
        "tests": dict(tests),
        "files": len(functions),
        "functions": sum(len(v) for v in functions.values()),
    }
    health["thin"] = thin_reasons(health, pods_by_job)
    return {
        "functions": {p: sorted(names) for p, names in sorted(functions.items())},
        "health": health,
        "healthy": not health["thin"],
    }


def thin_reasons(
    health: Mapping[str, Any], pods_by_job: Mapping[int, list[str]]
) -> list[str]:
    """Why a step's row is too weak to skip the step on; empty means healthy.
    The rules are in .buildkite/README.md ("Building the step → code map")."""
    reasons = []
    tests = health["tests"]
    if health["outcome"] is None:
        reasons.append("step outcome unknown")
    elif health["outcome"] != "passed":
        reasons.append(f"step outcome {health['outcome']}")
    missing = sorted(set(range(health["jobs_expected"])) - set(health["jobs_seen"]))
    if missing:
        reasons.append(f"parallel jobs missing: {missing}")
    if health["pods"]:
        # Pods are known only from the folders they uploaded, so a missing pod
        # shows only against the other pods or jobs (every multi-pod step
        # records 2 pods today).
        if len(health["pods"]) < 2:
            reasons.append(f"only one pod recorded: {health['pods'][0]}")
        for job, pods in sorted(pods_by_job.items()):
            if absent := sorted(set(health["pods"]) - set(pods)):
                reasons.append(f"job {job} is missing pods {absent}")
    if health["silent_pods"]:
        reasons.append(
            f"pods {health['silent_pods']} recorded no functions of this repo"
        )
    if not health["functions"]:
        reasons.append("recorded no functions")
    if health["processes"] and not health["clean_exits"]:
        reasons.append("no process exited cleanly")
    if health["recorder_failures"]:
        reasons.append(
            f"the recorder did not start in {health['recorder_failures']} file(s)"
        )
    if health["recorder_errors"]:
        reasons.append(f"the recorder lost {health['recorder_errors']} record(s)")
    if health["incomplete_uploads"]:
        reasons.append(f"incomplete uploads in {health['incomplete_uploads']}")
    if health["missing_recordings"]:
        reasons.append(
            f"{health['missing_recordings']} pytest process(es) that selected "
            "tests left no recording"
        )
    if tests.get("unfinished_sessions"):
        reasons.append("a pytest session did not finish")
    if (tests.get("sessions") or tests.get("collected_sessions")) and not tests.get(
        "passed"
    ):
        reasons.append("no test passed")
    return reasons


def split_generation(step_key: str) -> tuple[str, str]:
    """(TPU generation name, key without its prefix); "" when it has none."""
    for gen in tpu_generations.TPU_GENERATIONS_BY_NAME.values():
        if step_key.startswith(gen.key_prefix):
            return gen.name, step_key[len(gen.key_prefix) :]
    return "", step_key


def pr_keys(repo: pathlib.Path) -> set[str]:
    """The step keys pipeline_tests.yml defines (no generation prefix).

    Raises OSError if the file cannot be read: without it every Nightly step
    would keep its own key, and the map would name no PR unit-test step.
    """
    return set(_KEY_RE.findall((repo / TESTS_PIPELINE).read_text(encoding="utf-8")))


def pr_name(key: str, keys: set[str]) -> str:
    """The PR step a Nightly step stands for: `<x>_nightly` is `<x>_pr` when
    pipeline_tests.yml has that step, else the key as is.

    The Nightly step runs the PR step's tests and more (its marker filter
    keeps the nightly ones), so it can only credit the PR step with too much
    code, which runs it more often, never less.
    """
    if key.endswith(_NIGHTLY_SUFFIX):
        twin = key[: -len(_NIGHTLY_SUFFIX)] + _PR_SUFFIX
        if twin in keys:
            return twin
    return key


def merge_rows(recorded: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The row for the recorded steps (key, build_step row) standing for one PR
    step: the step's own row, or, for several, an always-thin union with each
    step's health under `by_step`."""
    keys = [key for key, _ in recorded]
    if len(recorded) == 1:
        return {**recorded[0][1], "recorded_as": keys}
    functions: dict[str, set[str]] = defaultdict(set)
    tests: dict[str, int] = defaultdict(int)
    for _, row in recorded:
        for path, names in row["functions"].items():
            functions[path].update(names)
        for name, count in row["health"]["tests"].items():
            tests[name] += count
    healths = [row["health"] for _, row in recorded]
    outcomes = {h["outcome"] for h in healths}
    health: dict[str, Any] = {
        "outcome": outcomes.pop() if len(outcomes) == 1 else "mixed",
        "jobs_expected": max(h["jobs_expected"] for h in healths),
        "jobs_seen": sorted({j for h in healths for j in h["jobs_seen"]}),
        "tests": dict(tests),
        "files": len(functions),
        "functions": sum(len(v) for v in functions.values()),
        "by_step": {key: row["health"] for key, row in recorded},
    }
    for name in ("pods", "silent_pods", "incomplete_uploads", "retries"):
        health[name] = sorted({v for h in healths for v in h[name]})
    for name in (
        "processes",
        "clean_exits",
        "recorder_errors",
        "recorder_failures",
        "missing_recordings",
    ):
        health[name] = sum(h[name] for h in healths)
    health["thin"] = [
        f"{key}: {reason}" for key, row in recorded for reason in row["health"]["thin"]
    ] + [f"recorded as several steps: {keys}"]
    return {
        "functions": {p: sorted(names) for p, names in sorted(functions.items())},
        "health": health,
        "healthy": False,
        "recorded_as": keys,
    }


def build_map(
    download: pathlib.Path,
    *,
    repo: pathlib.Path,
    commit: str,
    outcomes: Mapping[str, str],
    build: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The map: {version, commit, build, generations: {gen: {step: row}}}."""
    paths = RepoPaths(repo)
    keys = pr_keys(repo)
    # generation -> PR step -> the recorded steps standing for it.
    recorded: dict[str, dict[str, list[tuple[str, dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for step_key, jobs in sorted(collect(download).items()):
        gen, key = split_generation(step_key)
        row = build_step(jobs, paths, outcomes.get(step_key))
        recorded[gen][pr_name(key, keys)].append((step_key, row))
    return {
        "version": MAP_VERSION,
        "commit": commit,
        "build": dict(build or {}),
        "generations": {
            gen: {name: merge_rows(rows) for name, rows in sorted(steps.items())}
            for gen, steps in sorted(recorded.items())
        },
    }


def agent_outcomes(
    step_keys: Iterable[str],
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, str]:
    """Each step's outcome in this build, from `buildkite-agent step get`.

    A step the agent cannot answer for is left out, with a warning, which the
    map reads as "outcome unknown", so the step is never skipped on.
    """
    outcomes = {}
    for key in step_keys:
        try:
            proc = run(
                ["buildkite-agent", "step", "get", "outcome", "--step", key],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"WARNING: no outcome for {key}: {exc}", file=sys.stderr)
            continue
        value = (proc.stdout or "").strip()
        if proc.returncode == 0 and value:
            outcomes[key] = value
        else:
            why = (
                f"buildkite-agent exited {proc.returncode}"
                if proc.returncode
                else "buildkite-agent printed nothing"
            )
            print(f"WARNING: no outcome for {key}: {why}", file=sys.stderr)
    return outcomes


def summary(step_map: Mapping[str, Any]) -> list[str]:
    lines = []
    for gen, steps in step_map["generations"].items():
        for name, row in steps.items():
            h = row["health"]
            status = "healthy" if row["healthy"] else "THIN: " + "; ".join(h["thin"])
            lines.append(
                f"{gen or '-'} {name} (recorded as {', '.join(row['recorded_as'])}): "
                f"{h['functions']} functions in {h['files']} files, jobs "
                f"{len(h['jobs_seen'])}/{h['jobs_expected']}, pods {h['pods'] or '-'}, "
                f"{h['processes']} processes ({h['clean_exits']} clean exits), {status}"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "download", type=pathlib.Path, help="where the recordings were downloaded"
    )
    ap.add_argument("--commit", required=True, help="the commit the recordings ran at")
    ap.add_argument("--repo", type=pathlib.Path, default=pathlib.Path.cwd())
    ap.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("diff_aware_map.json")
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--outcomes-from-agent",
        action="store_true",
        help="ask buildkite-agent for each recorded step's outcome",
    )
    source.add_argument(
        "--outcomes", type=pathlib.Path, help="a JSON file of step key -> outcome"
    )
    args = ap.parse_args(argv)

    recorded = sorted(collect(args.download))
    if not recorded:
        print(
            f"No diff-aware recordings under {args.download / RECORDINGS_DIR}",
            file=sys.stderr,
        )
        return 2
    if args.outcomes_from_agent:
        outcomes = agent_outcomes(recorded)
    elif args.outcomes:
        outcomes = json.loads(args.outcomes.read_text(encoding="utf-8"))
    else:
        outcomes = {}
    try:
        step_map = build_map(
            args.download,
            repo=args.repo,
            commit=args.commit,
            outcomes=outcomes,
            build={k: os.environ[k] for k in _BUILD_ENV if os.environ.get(k)},
        )
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(step_map, sort_keys=True) + "\n", encoding="utf-8")
    print("\n".join(summary(step_map)))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
