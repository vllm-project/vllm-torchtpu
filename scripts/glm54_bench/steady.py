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
"""Reduce unprofiled C128 scheduler timestamps on synchronized host clocks."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

_ID = re.compile(r"glm54-(benchmark|replay)-([0-9a-f]{32})-(\d+)\b")
_DP = 16
_BATCH = 8
_CHIPS = 16
_DRAFT = 5
_Run = list[tuple[int, int, int]]


def collect(root: Path) -> dict:
    """Split each DP's observations at missing, partial or final steps."""
    waves = defaultdict(lambda: defaultdict(list))
    for rank in range(_DP):
        path = root / f"host-{rank // 4}/steps-{rank}.jsonl"
        expected = set(range(rank, _DP * _BATCH, _DP))
        prev_step = prev_time = 0
        for line in path.read_text().splitlines():
            step, stamp, full, outputs = json.loads(line)
            if step <= prev_step or stamp <= prev_time:
                raise ValueError(f"Nonmonotonic scheduler log: {path}")
            prev_step, prev_time = step, stamp
            matches = [_ID.search(key) for key in outputs]
            if not matches or not all(matches):
                raise ValueError(f"Missing benchmark request ID in {path}")
            labels = {(m[1], m[2]) for m in matches}
            indices = {int(m[3]) for m in matches}
            if len(labels) != 1 or not indices <= expected:
                raise ValueError(f"Mixed trials or unexpected routing in {path}")
            runs = waves[labels.pop()][rank]
            if (
                not full
                or indices != expected
                or len(outputs) != _BATCH
                or any(n is None for n in outputs.values())
            ):
                continue
            if any(not 1 <= n <= _DRAFT + 1 for n in outputs.values()):
                raise ValueError(f"Invalid MTP output count in {path}")
            if not runs or runs[-1][-1][0] != step - 1:
                runs.append([])
            runs[-1].append((step, stamp, sum(outputs.values())))
    if not waves:
        raise ValueError("No measurement steps found")
    return waves


def _overlap(groups: dict[int, list[_Run]]) -> tuple[list[_Run], int, int]:
    """Take the longest continuous overlap, retaining whole intervals only."""
    if len(groups) != _DP:
        raise ValueError("Expected 16 data-parallel groups")
    series = [iter(groups[rank]) for rank in range(_DP)]
    runs = [next(it, None) for it in series]
    best = None
    duration = 0
    while all(runs):
        start = max(r[0][1] for r in runs)
        end = min(r[-1][1] for r in runs)
        if end - start > duration:
            window = [[s for s in r if start <= s[1] <= end] for r in runs]
            if all(len(w) >= 2 for w in window):
                best = window, start, end
                duration = end - start
        for rank, run in enumerate(runs):
            if run[-1][1] == end:
                runs[rank] = next(series[rank], None)
    if best is None:
        raise ValueError("No common full-batch interval")
    return best


def common_window(groups: dict[int, list[_Run]]) -> list[_Run]:
    return _overlap(groups)[0]


def summarize(groups: dict[int, list[_Run]]) -> dict:
    window, start, end = _overlap(groups)
    ranks = []
    for rank, steps in enumerate(window):
        elapsed_s = (steps[-1][1] - steps[0][1]) / 1e9
        # The first completion establishes the left edge. Its output belongs
        # to the preceding interval and must not inflate this window.
        emitted = sum(n for _, _, n in steps[1:])
        # For non-final autoregressive steps vLLM accepts n - 1 drafts.
        # There is one ordinary sampled token per request, even for n=1.
        verified = _BATCH * (len(steps) - 1)
        ranks.append(
            dict(
                dp=rank,
                first_step=steps[0][0],
                last_step=steps[-1][0],
                verified_requests=verified,
                drafted=verified * _DRAFT,
                accepted=emitted - verified,
                start_ns=steps[0][1],
                end_ns=steps[-1][1],
                intervals=len(steps) - 1,
                emitted=emitted,
                elapsed_s=elapsed_s,
                step_ms=1000 * elapsed_s / (len(steps) - 1),
                full_runs=len(groups[rank]),
            )
        )
    step_ms = mean(r["step_ms"] for r in ranks)
    totals = {
        name: sum(r[name] for r in ranks)
        for name in ("verified_requests", "drafted", "accepted", "emitted")
    }
    return dict(
        **totals,
        common_start_ns=start,
        common_end_ns=end,
        step_ms=step_ms,
        per_dp=ranks,
        emitted_tok_s_chip=sum(r["emitted"] / r["elapsed_s"] for r in ranks) / _CHIPS,
        fixed_3p3_tok_s_chip=_DP * _BATCH * 3.3 * 1000 / _CHIPS / step_ms,
        mean_tokens_per_verify=totals["emitted"] / totals["verified_requests"],
        draft_acceptance=totals["accepted"] / totals["drafted"],
    )


def decode(root: Path) -> dict:
    waves = collect(root)
    for phase in ("benchmark", "replay"):
        client = root / f"{phase}.json"
        if not client.exists():
            continue
        report = json.loads(client.read_text())
        expected = {t["id"] for t in report["trials"] if t["phase"] == phase}
        actual = {trial for name, trial in waves if phase == name}
        if not report["complete"] or not expected or actual != expected:
            raise ValueError(f"Incomplete or mismatched {phase} client report")
    return {
        f"{name}-{trial}": summarize(groups) for (name, trial), groups in waves.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(decode(parser.parse_args().root), indent=2))
