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
import pytest
import torch

from vllm_torchtpu.compilation.direct_call import (
    DirectCompiled,
    direct_compile_method,
)


def _scaled_sum(x, y, scale: int):
    return x * scale + y, (x - y).sum()


def _fail(*args):
    raise AssertionError("torch.compile entered for a warmed specialization")


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_warmed_specialization_skips_torch_compile():
    fn = DirectCompiled(_scaled_sum, backend="eager")
    x, y = torch.arange(6.0), torch.ones(6)
    first = fn(x, y, 3)
    compiled = fn._compiled
    fn._compiled = _fail
    for a, b in ((x, y), (torch.randn(6), torch.randn(6))):
        got = fn(a, b, 3)
        want = _scaled_sum(a, b, 3)
        assert all(torch.equal(g, w) for g, w in zip(got, want))
    assert all(torch.equal(g, w) for g, w in zip(first, _scaled_sum(x, y, 3)))
    fn._compiled = compiled
    # Another shape, scale value or dtype is another specialization.
    for args in ((torch.ones(4), torch.ones(4), 3), (x, y, 2), (x.double(), y, 3)):
        got = fn(*args)
        assert all(torch.equal(g, w) for g, w in zip(got, _scaled_sum(*args)))
    assert len(fn._direct) == 4


def test_key_separates_aliased_and_strided_inputs():
    fn = DirectCompiled(_scaled_sum, backend="eager")
    x, y = torch.arange(6.0), torch.ones(6)
    fn(x, y, 1)
    fn(x, x, 1)
    fn(torch.arange(12.0)[::2], y, 1)
    with torch.inference_mode():
        fn(torch.arange(6.0), torch.ones(6), 1)
    assert len(fn._direct) == 4


def test_unkeyable_arguments_go_through_torch_compile():
    fn = DirectCompiled(lambda x, opts: x * opts["scale"], backend="eager")
    out = fn(torch.ones(2), {"scale": 2.0})
    assert torch.equal(out, torch.full((2,), 2.0))
    assert not fn._direct


def test_in_place_update_of_an_input_is_written_back():
    def bump(x, idx):
        x.index_put_((idx,), torch.zeros_like(idx, dtype=x.dtype))

    fn = DirectCompiled(bump, backend="eager")
    fn(torch.ones(4), torch.tensor([0]))
    fn._compiled = _fail
    x = torch.ones(4)
    fn(x, torch.tensor([2]))
    assert torch.equal(x, torch.tensor([1.0, 1.0, 0.0, 1.0]))


def test_warmed_program_traces_into_an_enclosing_compiled_program():
    fn = DirectCompiled(_scaled_sum, backend="eager")
    x, y = torch.arange(6.0), torch.ones(6)
    fn(x, y, 3)  # warmed eagerly first, as the runner's precompile does

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def outer(a, b):
        out, total = fn(a, b, 3)
        return out + total

    out, total = _scaled_sum(x, y, 3)
    assert torch.equal(outer(x, y), out + total)


def test_closure_over_an_object_runs_directly():
    class Sampler:
        def __init__(self, scale):
            self.scale = scale
            sampler = self

            def body(x):
                return sampler._body(x)

            self.program = DirectCompiled(body, backend="eager")

        def _body(self, x):
            return x * self.scale

    s = Sampler(3.0)
    x = torch.arange(4.0)
    assert torch.equal(s.program(x), x * 3)
    s.program._compiled = _fail
    assert torch.equal(s.program(torch.ones(4)), torch.full((4,), 3.0))


def test_direct_method_binds_each_instance():
    class Head:
        def __init__(self, scale):
            self.scale = scale

        @direct_compile_method(backend="eager")
        def apply(self, x):
            return x * self.scale

    a, b = Head(2.0), Head(5.0)
    x = torch.ones(3)
    assert torch.equal(a.apply(x), x * 2)
    assert torch.equal(b.apply(x), x * 5)
    assert a.apply is a.apply and a.apply is not b.apply
    assert a.apply._fn.__code__ is not b.apply._fn.__code__
    assert a.apply._fn.__qualname__.endswith("Head.apply")
    assert torch.equal(Head.apply(b, x), x * 5)
    a.apply._compiled = b.apply._compiled = _fail
    assert torch.equal(a.apply(torch.arange(3.0)), torch.arange(3.0) * 2)
    assert torch.equal(b.apply(x), x * 5)
    # An instance attribute still replaces the method, as for a plain one.
    a.apply = lambda x: x
    assert a.apply(x) is x
