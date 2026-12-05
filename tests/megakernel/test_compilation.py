# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The precompile's graphs take the operands an executed op takes: a tensor
passed more than once (the DSpark op's draft weights share the target's
embedding and head) is one placeholder and one graph input."""

import pytest
import torch

from vllm_torchtpu.megakernel import compilation

pytestmark = pytest.mark.cpu_test


def test_a_tensor_passed_twice_is_one_graph_input(monkeypatch):
    made = []

    def placeholder(tensor):
        made.append(tensor)
        return object()

    monkeypatch.setattr(compilation, "_placeholder", placeholder)
    vector, embed, head, layer = (torch.zeros(2) for _ in range(4))
    # vector, the target's weights, the draft's weights (sharing two).
    operands = (vector, [embed, layer, head], [embed, head, torch.zeros(3)])
    inputs, flat = compilation._placeholders(operands)

    assert len(made) == 5
    assert inputs[1][0] is inputs[2][0] and inputs[1][2] is inputs[2][1]
    assert flat == [inputs[0], *inputs[1], inputs[2][2]]
    assert len({id(x) for x in flat}) == len(flat)


def test_distinct_tensors_keep_their_order(monkeypatch):
    monkeypatch.setattr(compilation, "_placeholder", lambda tensor: object())
    tensors = [torch.zeros(1) for _ in range(5)]
    inputs, flat = compilation._placeholders((tensors[0], tensors[1:3], tensors[3:]))

    assert flat == [inputs[0], *inputs[1], *inputs[2]]
