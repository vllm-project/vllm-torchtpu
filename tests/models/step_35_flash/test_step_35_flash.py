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
"""CPU tests for Step-3.5-Flash's TPU model directory."""

from types import SimpleNamespace

import pytest
from torch import nn
from vllm.model_executor.models.step3p5 import FusedMoEBlock

from vllm_torchtpu.models.step_35_flash.model import set_routed_swiglu_limits


def _moe_block(layer_idx: int) -> FusedMoEBlock:
    """A FusedMoEBlock shell with the attributes the setter reads, no weights."""
    block = FusedMoEBlock.__new__(FusedMoEBlock)
    nn.Module.__init__(block)
    block.layer_idx = layer_idx
    moe_config = SimpleNamespace(swiglu_limit=None)
    block.experts = SimpleNamespace(
        moe_config=moe_config, routed_experts=SimpleNamespace(swiglu_limit=None)
    )
    return block


@pytest.mark.parametrize(
    ("limits", "want"),
    [
        ([0.0, 0.0, 7, 7.0], [None, None, 7.0, 7.0]),
        ([0.0, 0.0], [None, None, None, None]),
        (None, [None, None, None, None]),
    ],
)
def test_routed_swiglu_limits_follow_config(limits, want):
    model = nn.ModuleList([_moe_block(i) for i in range(4)])

    set_routed_swiglu_limits(model, limits)

    for block, limit in zip(model, want, strict=True):
        assert block.experts.moe_config.swiglu_limit == limit
        assert block.experts.routed_experts.swiglu_limit == limit
