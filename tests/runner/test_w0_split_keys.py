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
"""W0 refuses QSA layers that keep whole compressed keys: the programs write
each rank's owned compressed-key units only."""

import pytest
from torch import nn

from vllm_torchtpu.runner import w0_step


def _layers(compressed):
    layers = nn.ModuleList()
    for i, t in enumerate(("full_attention", "linear_attention", "full_attention")):
        layer = nn.Module()
        layer.layer_type = t
        if t == "full_attention":
            layer.self_attn = nn.Module()
            layer.self_attn.prefix = f"model.layers.{i}.self_attn"
            layer.self_attn._compressed_dcp = compressed
        layers.append(layer)
    return layers


def test_whole_compressed_keys_refused():
    w0_step.require_split_keys(_layers(True))
    with pytest.raises(RuntimeError, match="2 QSA layers keep whole compressed keys"):
        w0_step.require_split_keys(_layers(False))
