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
"""The expert placement tables and small collectives of the validation
entries' decode legs."""

import json
import pathlib

import pytest
import yaml

from vllm_torchtpu.distributed import collectives_options
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.models import qwen3_5

pytestmark = pytest.mark.cpu_test

VALIDATION = pathlib.Path(qwen3_5.__file__).parent / "validation"
POINTS = sorted(VALIDATION.glob("p*.yaml"))
# The tables the decode legs' $EXPERT_PLACEMENT_TABLE stands for (README.md):
# 68 slots per rank (64 experts, 4 copies) on the TP8 points, a permutation of
# the 512 experts (64 per rank) on the DP4 x TP2 point.
TP8_TABLE = VALIDATION / "expert_placement_tp8_ep8_agentx_corr_c32.json"
DP8_TABLE = VALIDATION / "expert_placement_dp8_ep8.json"


def placement_table(path: pathlib.Path) -> pathlib.Path:
    """The table $EXPERT_PLACEMENT_TABLE stands for in this point's decode leg."""
    return DP8_TABLE if "dp4tp2" in path.stem else TP8_TABLE


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_decode_legs_place_their_experts_with_a_table_here(path):
    """Each decode leg names its table through the $EXPERT_PLACEMENT_TABLE
    placeholder; README.md says which table of this directory it stands for."""
    entry = yaml.safe_load(path.read_text())
    decode, prefill = entry["legs"]["decode"], entry["legs"]["prefill"]
    assert decode["env"]["TPU_EXPERT_PLACEMENT"] == "$EXPERT_PLACEMENT_TABLE"
    placement = expert_placement.parse(json.loads(placement_table(path).read_text()))
    # TP8 decode carries the copies table, DP4 x TP2 decode the permutation.
    want = 64 if "dp4tp2" in path.stem else 68
    assert placement.slots_per_rank == want
    assert "TPU_EXPERT_PLACEMENT" not in prefill["env"]


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_decode_legs_arm_the_small_collectives(path):
    entry = yaml.safe_load(path.read_text())
    decode = entry["legs"]["decode"]["additional_config"]
    prefill = entry["legs"]["prefill"]["additional_config"]
    assert collectives_options.get(_Config(decode)).small_all_reduce is True
    assert collectives_options.get(_Config(prefill)).small_all_reduce is False


class _Config:
    def __init__(self, additional_config):
        self.additional_config = additional_config
