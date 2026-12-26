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
"""The lean copy of a Dynamo-transformed forward (compilation/lean_forward.py)."""

import torch

from vllm_torchtpu.compilation import lean_forward


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)


def _graph(weight, x):
    return x @ weight.T, x


def _unpacking_forward(self, x):
    # As Dynamo writes a side-effect-free forward: the graph call's outputs
    # unpacked onto the stack (UNPACK_SEQUENCE), then returned.
    out, _ = _graph(self._modules["lin"]._parameters["weight"], x)
    return out


def test_a_forward_that_unpacks_the_graph_outputs_is_rewritten():
    model = _Model()
    x = torch.randn(3, 4)

    lean = lean_forward.lean_function(_unpacking_forward, model)

    assert lean.__lean_source__ is not None
    torch.testing.assert_close(lean(model, x), _unpacking_forward(model, x))
