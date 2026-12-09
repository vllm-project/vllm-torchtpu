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
"""Summarize complete steady steps across all data-parallel replicas."""

import argparse
import json
import re
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def decode(root):
    series = {}
    for path in root.glob("host-*/**/steps-*.jsonl"):
        times = []
        full_batch = None
        left_full_batch = False
        for line in path.read_text().splitlines():
            stamp, rows, _ = json.loads(line)
            if len(rows) == 8 and all("glm52-90k-c128-measure-" in key for key in rows):
                if left_full_batch or (
                    full_batch is not None and rows.keys() != full_batch
                ):
                    raise ValueError(
                        f"Disjoint full batches in {path}; use a fresh run"
                    )
                full_batch = rows.keys()
                times.append(stamp)
            elif times:
                left_full_batch = True
        if times:
            series[str(path)] = times
    if len(series) != 16:
        raise ValueError(f"Expected one measurement per DP, found {len(series)} files")
    start = max(t[0] for t in series.values())
    end = min(t[-1] for t in series.values())
    means, counts = [], []
    for times in series.values():
        window = [t for t in times if start <= t <= end]
        if len(window) < 2:
            raise ValueError("No common full-batch interval")
        counts.append(len(window) - 1)
        means.append((window[-1] - window[0]) / (len(window) - 1) / 1e6)
    step_ms = mean(means)
    return dict(
        step_ms=step_ms,
        intervals_per_dp=counts,
        fixed_3p3_tok_s_chip=128 * 3.3 * 1000 / 16 / step_ms,
    )


def last_stage_ends(path):
    from vllm_torchtpu.tools.xplane_pb2 import XSpace

    trace = XSpace.FromString(path.read_bytes())
    # A v7x physical-chip trace contains both logical devices. PP3 shares
    # the file emitted by the preceding even rank and occupies device 1.
    plane = next(p for p in trace.planes if p.name == "/device:TPU:1")
    lines = {line.name: line for line in plane.lines}
    ops = lines["XLA Ops"]
    modules = lines["XLA Modules"]
    op_starts = sorted(ops.timestamp_ns * 1000 + e.offset_ps for e in ops.events)
    candidates = defaultdict(list)
    for index, event in enumerate(modules.events):
        start = modules.timestamp_ns * 1000 + event.offset_ps
        end = start + event.duration_ps
        count = bisect_left(op_starts, end) - bisect_left(op_starts, start)
        candidates[event.metadata_id, count].append((index, end))
    # Complete invocations have the same module ID and op count. Discard
    # truncated modules at the capture boundaries and small helper graphs.
    groups = [
        (count, rows)
        for (_, count), rows in candidates.items()
        if len(rows) >= 3 and count > 0
    ]
    if not groups:
        raise ValueError(f"No repeated complete model module in {path}")
    _, rows = max(groups, key=lambda pair: pair[0])
    return [end for _, end in rows]


def prefill(root, case):
    ranks = {}
    for path in root.glob(f"host-*/profile/{case}/**/rank*.xplane.pb"):
        rank = int(re.match(r"rank(\d+)_", path.name)[1])
        if rank % 4 != 2:
            continue
        if rank in ranks:
            raise ValueError(
                f"Multiple captures for rank {rank}; use a fresh output directory"
            )
        ranks[rank] = last_stage_ends(path)
    if set(ranks) != {2, 6, 10, 14} or len({len(v) for v in ranks.values()}) != 1:
        raise ValueError(f"Incomplete PP3 coverage: {list(ranks)}")
    periods = [
        [(b - a) / 1e9 for a, b in zip(times, times[1:])] for times in ranks.values()
    ]
    slowest = [max(group) for group in zip(*periods, strict=True)]
    step_ms = median(slowest)
    return dict(
        chunk_ms=step_ms,
        intervals_ms=slowest,
        new_tok_s_chip=4 * 1024 * 1000 / 8 / step_ms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefill", "decode"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = (
        decode(args.root)
        if args.mode == "decode"
        else {case: prefill(args.root, case) for case in ("prefill-c16", "prefill-c32")}
    )
    print(json.dumps(result, indent=2))
