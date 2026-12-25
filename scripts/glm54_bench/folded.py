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
"""Describe one PP4 chunk on one DP column. Does not start a TPU pipeline."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Transfer:
    """Ordered message within one chunk. Both 1 -> 2 visits need distinct IDs."""

    hop: int
    src: int
    dst: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class Visit:
    """TopK table keys are original checkpoint layer numbers."""

    stage: int
    slots: tuple[int, ...]
    original_layers: tuple[int, ...]
    topk_sources: tuple[int, ...]
    keep_topk: tuple[int, ...]
    read_topk: tuple[int, ...]
    before_layers: tuple[str, ...]
    after_layers: tuple[str, ...]
    receive: Transfer | None
    send: Transfer | None


def build_plan(config: dict[str, Any], layer_map: dict[str, Any]) -> tuple[Visit, ...]:
    """Plan the reduced 4/2/4/2 split, keeping each alias with its source."""
    original = layer_map["physical_to_original"]
    physical = layer_map["effective_to_physical"]
    if (
        config["num_hidden_layers"] != 12
        or config["loop_prelude_layers"] != 4
        or config["loop_layers"] != 6
        or config["loop_cycles"] != 2
        or config["loop_coda_layers"] != 2
        or original != [*range(4), *range(26, 32), 54, 55]
        or physical != [*range(10), *range(4, 12)]
    ):
        raise ValueError("Expected the 12-layer, 18-slot crop from prepare.py")

    # A shared layer inherits the most recent full table in physical order.
    # Loop 1 reuses that exact table, including after an intervening update.
    anchors = []
    for layer, kind in zip(original, config["indexer_types"], strict=True):
        if kind == "full":
            anchors.append(layer)
        elif kind == "shared" and anchors:
            anchors.append(anchors[-1])
        else:
            raise ValueError(f"Invalid indexer {kind!r} at layer {layer}")
    if anchors[4:10] != [26, 26, 26, 26, 30, 30] or anchors[10] != 54:
        raise ValueError("Expected loop anchors 26 and 30, then coda anchor 54")

    # PP1 commits gate 0 after the return. Gate 1 closes at PP2, so its
    # input and beta travel with the second 1 -> 2 activation.
    edges = (
        Transfer(0, 0, 1, ("activation",)),
        Transfer(1, 1, 2, ("activation", "topk_26")),
        Transfer(2, 2, 1, ("activation",)),
        Transfer(3, 1, 2, ("activation", "cycle_input_1", "beta_1")),
        Transfer(4, 2, 3, ("activation",)),
    )
    bounds = (0, 4, 6, 10, 12, 16, 18)
    before = {4: ("open_gate_0",), 10: ("commit_gate_0", "open_gate_1")}
    visits = []
    for i, (start, stop) in enumerate(pairwise(bounds)):
        slots = tuple(range(start, stop))
        sources = tuple(anchors[p] for p in physical[start:stop])
        tables = tuple(dict.fromkeys(sources))
        visits.append(
            Visit(
                stage=edges[i - 1].dst if i else 0,
                slots=slots,
                original_layers=tuple(original[p] for p in physical[start:stop]),
                topk_sources=sources,
                keep_topk=tables if 4 <= start < 10 else (),
                read_topk=tables if 10 <= start < 16 else (),
                before_layers=before.get(start, ()),
                after_layers=("commit_gate_1",) if stop == 16 else (),
                receive=edges[i - 1] if i else None,
                send=edges[i] if i < len(edges) else None,
            )
        )
    return tuple(visits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    model = parser.parse_args().model
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    mapping = json.loads((model / "layer_map.json").read_text(encoding="utf-8"))
    plan = build_plan(config, mapping)
    sys.stdout.write(json.dumps([asdict(v) for v in plan], indent=2) + "\n")


if __name__ == "__main__":
    main()
