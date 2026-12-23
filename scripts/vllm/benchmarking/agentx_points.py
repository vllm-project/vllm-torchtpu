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
"""Shared discovery for AgentX replay points under a benchmark results dir.

This module owns shared AgentX point discovery for benchmark tooling reading
from the results tree produced by `agentx_client.sh`. It defines one canonical
set of rules to find top-level `<label>_c<N>.json` aggregates and
`conc_<N>/.../profile_export_aiperf.json` exports, pair them on the same
`(parent_dir, concurrency)` scope, honor `HARD_TIMEOUT` markers, and reject
duplicate files within one scope.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AGENTX_EXPORT_FILENAME = "profile_export_aiperf.json"
HARD_TIMEOUT_FILENAME = "HARD_TIMEOUT"
# Concurrency N is a positive integer with no leading zero (matching
# agentx_client.sh's validator).
AGENTX_AGGREGATE_RE = re.compile(r"^(.+)_c([1-9]\d*)\.json$")
CONC_DIR_RE = re.compile(r"^conc_([1-9]\d*)$")
SPEED_GRID_FILENAME_RE = re.compile(r"^isl(\d+)_osl(\d+)_c(\d+)\.json$")

# Dotted metric paths in InferenceX <label>_c<N>.json aggregates.
AGGREGATE_OUTPUT_TPUT_PATH = "request_metrics.throughput.output.tokens_per_second"
AGGREGATE_P90_INTVTY_PATH = "request_metrics.latency.intvty.p90"


def dotted_get(data: Any, path: str) -> float | None:
    """Finite numeric value at a dotted path, or None when absent or invalid."""
    cur = data
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    if isinstance(cur, bool) or not isinstance(cur, (int, float)):
        return None
    val = float(cur)
    return val if math.isfinite(val) else None


@dataclass(frozen=True)
class DiscoveredAgentxPoint:
    """One discovered AgentX replay point under a results directory.

    A point pairs any top-level `<label>_c<N>.json` aggregate, any matching
    `profile_export_aiperf.json` export in the same `(parent_dir, concurrency)`
    scope, and any `HARD_TIMEOUT` marker affecting that scope.
    """

    key: str
    concurrency: int
    parent_dir: Path
    aggregate_path: Path | None = None
    export_path: Path | None = None
    hard_timeout: bool = False


def conc_dir_scope(results_dir: Path, path: Path) -> tuple[Path, int] | None:
    """Return `(parent_dir, conc)` for the innermost `conc_<N>` ancestor in root.

    Nested `conc_<N>/` paths resolve to their innermost `conc_<N>` directory.
    Returns `None` when `path` has no `conc_<N>` ancestor strictly below
    `results_dir` or escapes `results_dir` through a symlink.
    """
    root = results_dir.resolve()
    cur = path.parent.resolve()
    if not cur.is_relative_to(root):
        return None
    while True:
        match = CONC_DIR_RE.match(cur.name)
        if match and cur != root:
            return cur.parent, int(match.group(1))
        if cur == root or cur.parent == cur:
            return None
        cur = cur.parent


def has_hard_timeout_ancestor(results_dir: Path, path: Path) -> bool:
    """Check whether any directory from `path.parent` up to `results_dir` timed out."""
    root = results_dir.resolve()
    cur = path.parent.resolve()
    if not cur.is_relative_to(root):
        return False
    while True:
        if (cur / HARD_TIMEOUT_FILENAME).exists():
            return True
        if cur == root or cur.parent == cur:
            return False
        cur = cur.parent


def point_key_for_scope(root: Path, parent: Path | None, conc: int | None) -> str:
    """Canonical point key for a `(parent, conc)` scope relative to `root`."""
    base = f"c{conc}" if conc is not None else "profile_export_aiperf"
    if parent is not None and parent != root and parent.is_relative_to(root):
        return f"{parent.relative_to(root).as_posix()}/{base}"
    return base


def discover_agentx_points(
    results_dir: Path, *, include_conc_dirs: bool = False
) -> list[DiscoveredAgentxPoint]:
    """Discover all AgentX replay points under `results_dir`.

    Discovery rules:
      - Top-level `<label>_c<N>.json` aggregates (excluding `isl*_osl*_c*.json`
        and `results_*.json`), scoped to `(results_dir.resolve(), N)`.
      - `profile_export_aiperf.json` exports under any `conc_<N>/` directory
        (using the innermost `conc_<N>/` ancestor). Exports without a
        `conc_<N>/` ancestor are named on stderr and skipped.
      - `HARD_TIMEOUT` markers inside any `conc_<N>/` directory or on any
        ancestor inside `results_dir`.
      - When `include_conc_dirs` is True, every `conc_<N>/` directory inside
        `results_dir` also defines a point even when it has no export,
        aggregate, or `HARD_TIMEOUT` marker.

    Raises:
        ValueError: Two aggregates or two exports map to the same
            `(parent_dir, concurrency)` scope.
    """
    root = results_dir.resolve()

    timeout_scopes: set[tuple[Path, int]] = set()
    for marker in sorted(results_dir.rglob(HARD_TIMEOUT_FILENAME)):
        marker_dir = marker.parent.resolve()
        if not marker_dir.is_relative_to(root) or marker_dir == root:
            continue
        match = CONC_DIR_RE.match(marker_dir.name)
        if match:
            timeout_scopes.add((marker_dir.parent, int(match.group(1))))

    conc_dirs: dict[tuple[Path, int], Path] = {}
    if include_conc_dirs:
        for entry in sorted(results_dir.rglob("conc_*")):
            if not entry.is_dir():
                continue
            resolved_dir = entry.resolve()
            if not resolved_dir.is_relative_to(root) or resolved_dir == root:
                continue
            match = CONC_DIR_RE.match(resolved_dir.name)
            if match:
                conc_dirs[(resolved_dir.parent, int(match.group(1)))] = resolved_dir

    aggregates: dict[tuple[Path, int], Path] = {}
    for path in sorted(results_dir.glob("*_c*.json")):
        if (
            not path.is_file()
            or SPEED_GRID_FILENAME_RE.match(path.name)
            or path.name.startswith("results_")
        ):
            continue
        match = AGENTX_AGGREGATE_RE.match(path.name)
        if not match:
            continue
        conc = int(match.group(2))
        scope = (path.parent.resolve(), conc)
        if scope in aggregates:
            key = point_key_for_scope(root, scope[0], conc)
            raise ValueError(
                f"duplicate AgentX aggregate for point {key!r}: "
                f"{aggregates[scope]} and {path}"
            )
        aggregates[scope] = path

    exports: dict[tuple[Path, int], Path] = {}
    for path in sorted(results_dir.rglob(AGENTX_EXPORT_FILENAME)):
        if not path.is_file():
            continue
        scope = conc_dir_scope(results_dir, path)
        if scope is None:
            print(
                f"Skipping {path}: not under a conc_<N>/ directory, so not "
                "an AgentX point.",
                file=sys.stderr,
            )
            continue
        if scope in exports:
            key = point_key_for_scope(root, scope[0], scope[1])
            raise ValueError(
                f"duplicate AgentX concurrency point {key!r}: "
                f"{exports[scope]} and {path}"
            )
        exports[scope] = path

    points: list[DiscoveredAgentxPoint] = []
    for scope in set(aggregates) | set(exports) | timeout_scopes | set(conc_dirs):
        parent_dir, conc = scope
        agg_path = aggregates.get(scope)
        exp_path = exports.get(scope)
        conc_dir = conc_dirs.get(scope)
        hard_timeout = (
            scope in timeout_scopes
            or (
                agg_path is not None
                and has_hard_timeout_ancestor(results_dir, agg_path)
            )
            or (
                exp_path is not None
                and has_hard_timeout_ancestor(results_dir, exp_path)
            )
            or (
                conc_dir is not None
                and has_hard_timeout_ancestor(
                    results_dir, conc_dir / HARD_TIMEOUT_FILENAME
                )
            )
        )
        key = (
            agg_path.stem
            if agg_path is not None
            else point_key_for_scope(root, parent_dir, conc)
        )
        points.append(
            DiscoveredAgentxPoint(
                key=key,
                concurrency=conc,
                parent_dir=parent_dir,
                aggregate_path=agg_path,
                export_path=exp_path,
                hard_timeout=hard_timeout,
            )
        )

    return sorted(points, key=lambda p: (p.concurrency, p.key))
