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
"""Static compiled draft regions must ignore every dynamo dim mark a tensor carries."""

import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.eagle3 import _DYNAMO_MARK_ATTRS, _static_shape_args


def _marked(n: int) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32)
    torch._dynamo.mark_dynamic(t, 0)
    return t


def test_static_region_accepts_a_marked_tensor():
    torch._dynamo.reset()

    @_static_shape_args
    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def region(x, idx):
        return x[idx] * 2

    idx = torch.tensor([0, 2])
    plain = torch.arange(8, dtype=torch.float32)
    assert torch.equal(region(plain, idx), torch.tensor([0.0, 4.0]))
    marked = _marked(8)
    assert torch.equal(region(marked, idx), torch.tensor([0.0, 4.0]))
    # A fresh compile from a marked tensor, as the first draft step does.
    torch._dynamo.reset()
    assert torch.equal(region(_marked(8), idx), torch.tensor([0.0, 4.0]))


def test_marks_are_restored_after_the_call():
    @_static_shape_args
    def region(x):
        return {a: a in x.__dict__ for a in _DYNAMO_MARK_ATTRS}

    t = _marked(4)
    before = {a: a in t.__dict__ for a in _DYNAMO_MARK_ATTRS}
    seen = region(t)
    assert not any(seen.values())
    assert {a: a in t.__dict__ for a in _DYNAMO_MARK_ATTRS} == before


def test_runner_strips_the_same_marks():
    t = _marked(4)
    with TPUModelRunner._without_dynamo_marks(t) as (u,):
        assert not any(a in u.__dict__ for a in _DYNAMO_MARK_ATTRS)
    assert "_dynamo_dynamic_indices" in t.__dict__


def test_every_mark_torch_stamps_is_stripped():
    t = _marked(4)
    stamped = {a for a in t.__dict__ if "dynamo" in a}
    assert stamped <= set(_DYNAMO_MARK_ATTRS), stamped - set(_DYNAMO_MARK_ATTRS)
