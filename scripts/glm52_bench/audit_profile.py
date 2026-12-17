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
"""Check the complete per-rank XProf capture collected from one server session."""

import argparse
import json
import re
from pathlib import Path

from vllm_torchtpu.tools.xplane_pb2 import XSpace


def audit_case(root, case, ranks, steps):
    reports = []
    seen = set()
    for path in sorted(
        root.glob(f"host-*/profile/{case}/plugins/profile/*/rank*.xplane.pb")
    ):
        rank = int(re.fullmatch(r"rank(\d+)_.*\.xplane\.pb", path.name)[1])
        if rank in seen:
            raise ValueError(f"Duplicate trace for rank {rank}: {path}")
        seen.add(rank)
        host = path.parents[5]
        meta = json.loads((host / f"{case}-rank{rank}.json").read_text())
        rows = meta["rows"]
        tokens = 48 if case.startswith("decode") else 1024
        if (
            meta["rank"] != rank
            or len(rows) != steps
            or not all(row["ready"] and row["tokens"] == tokens for row in rows)
        ):
            raise ValueError(f"Incomplete capture for {path}")
        trace = XSpace.FromString(path.read_bytes())
        if trace.errors or trace.warnings:
            raise ValueError(
                f"{path}: errors={list(trace.errors)}, warnings={list(trace.warnings)}"
            )
        active = set()
        for plane in trace.planes:
            if any(line.events for line in plane.lines):
                active.add(plane.name.lower())
            for stat in plane.stats:
                name = plane.stat_metadata[stat.metadata_id].name.lower()
                if any(
                    word in name for word in ("drop", "truncat", "overflow", "lost")
                ):
                    field = stat.WhichOneof("value")
                    value = getattr(stat, field) if field else None
                    if field == "ref_value":
                        metadata = plane.stat_metadata.get(value)
                        value = metadata.name if metadata else value
                    if value not in (0, "", "0", "false", "False"):
                        raise ValueError(f"{path}: {name}={value}")
        if not active or (
            rank % 2 == 0
            and (
                "/device:tpu:0" not in active
                or not any("sparsecore" in n.replace("_", "") for n in active)
            )
        ):
            raise ValueError(f"Missing expected trace events in {path}")
        reports.append(dict(rank=rank, steps=steps, file=str(path)))
    if seen != set(range(ranks)):
        raise ValueError(f"{case}: expected ranks 0..{ranks - 1}, found {sorted(seen)}")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefill", "decode"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cases = (
        (("prefill-c16", 16, 4), ("prefill-c32", 16, 4))
        if args.mode == "prefill"
        else (("decode-90k-c128", 32, 6),)
    )
    print(
        json.dumps(
            {
                case: audit_case(args.root, case, ranks, steps)
                for case, ranks, steps in cases
            },
            indent=2,
        )
    )
