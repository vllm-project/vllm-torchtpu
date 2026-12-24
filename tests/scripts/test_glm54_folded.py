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
"""CPU checks for the single-chunk PP4 loop schedule."""

import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from scripts.glm54_bench import folded, prepare


def test_slot_owners_and_wire_order(tmp_path: Path) -> None:
    subprocess.run([sys.executable, prepare.__file__, "--output", tmp_path], check=True)
    visits = json.loads(
        subprocess.check_output([sys.executable, folded.__file__, "--model", tmp_path])
    )
    owners = [v["stage"] for v in visits for _ in v["slots"]]
    assert [v["stage"] for v in visits] == [0, 1, 2, 1, 2, 3]
    assert [slot for v in visits for slot in v["slots"]] == list(range(18))
    assert owners[4:10] == owners[10:16] == [1, 1, 2, 2, 2, 2]
    assert visits[0]["receive"] is None and visits[-1]["send"] is None
    for i, (src, dst) in enumerate(pairwise(visits)):
        edge = src["send"]
        assert edge == dst["receive"]
        assert (edge["hop"], edge["src"], edge["dst"]) == (
            i,
            src["stage"],
            dst["stage"],
        )
        assert edge["fields"][0] == "activation"


def test_plan_keeps_both_topk_tables_and_commits_gates_once() -> None:
    plan = folded.build_plan(prepare.build_config(), prepare.build_layer_map())
    _, first, second, revisit_first, revisit_second, _ = plan
    assert first.keep_topk == revisit_first.read_topk == (26,)
    assert second.keep_topk == revisit_second.read_topk == (26, 30)
    assert second.topk_sources == revisit_second.topk_sources == (26, 26, 30, 30)
    assert first.send and first.send.fields == ("activation", "topk_26")
    assert second.send and second.send.fields == ("activation",)
    assert revisit_first.send and revisit_first.send.fields == (
        "activation",
        "cycle_input_1",
        "beta_1",
    )
    assert [
        (v.stage, v.before_layers, v.after_layers)
        for v in plan
        if v.before_layers or v.after_layers
    ] == [
        (1, ("open_gate_0",), ()),
        (1, ("commit_gate_0", "open_gate_1"), ()),
        (2, (), ("commit_gate_1",)),
    ]


@pytest.mark.parametrize("problem", ["wrong_owner", "missing_anchor", "extra_cycle"])
def test_unsupported_layout_rejected(problem: str) -> None:
    config, mapping = prepare.build_config(), prepare.build_layer_map()
    if problem == "wrong_owner":
        mapping["effective_to_physical"][10] = 6
    elif problem == "missing_anchor":
        config["indexer_types"][8] = "shared"
    else:
        config["loop_cycles"] = 3
    with pytest.raises(ValueError):
        folded.build_plan(config, mapping)
