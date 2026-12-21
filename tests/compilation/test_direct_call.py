# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_torchtpu.compilation.direct_call import DirectCompiled, GuardSelectedCompiled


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
    assert len(fn._direct) == 3


def test_compiled_for_reports_the_compiled_specializations():
    fn = DirectCompiled(_scaled_sum, backend="eager")
    x, y = torch.arange(6.0), torch.ones(6)
    assert not fn.compiled_for(x, y, 3)
    fn(x, y, 3)
    assert fn.compiled_for(torch.randn(6), torch.randn(6), 3)
    assert not fn.compiled_for(x, y, 2)
    assert not fn.compiled_for(x, x, 3)
    assert fn.num_specializations == 1


def test_call_if_compiled_runs_only_compiled_specializations():
    fn = DirectCompiled(_scaled_sum, backend="eager")
    x, y = torch.arange(6.0), torch.ones(6)
    compiled, fn._compiled = fn._compiled, _fail
    assert fn.call_if_compiled(x, y, 3) is None
    fn._compiled = compiled
    fn(x, y, 3)
    fn._compiled = _fail
    a, b = torch.randn(6), torch.randn(6)
    got = fn.call_if_compiled(a, b, 3)
    assert all(torch.equal(g, w) for g, w in zip(got, _scaled_sum(a, b, 3)))
    assert fn.call_if_compiled(x, y, 2) is None
    assert fn.call_if_compiled(x, x, 3) is None
    assert fn.num_specializations == 1


def test_unkeyable_arguments_go_through_torch_compile():
    fn = DirectCompiled(lambda x, opts: x * opts["scale"], backend="eager")
    out = fn(torch.ones(2), {"scale": 2.0})
    assert torch.equal(out, torch.full((2,), 2.0))
    assert not fn._direct


_STATE = {"scale": 2}


def _reads_state(x):
    return x * _STATE["scale"]


def test_guard_selected_entries_skip_torch_compile_and_keep_guards():
    fn = GuardSelectedCompiled(_reads_state, backend="eager")
    x = torch.arange(4.0)
    assert torch.equal(fn(x), x * 2)
    compiled = fn._compiled
    fn._compiled = _fail
    assert torch.equal(fn(torch.ones(4)), torch.full((4,), 2.0))
    fn._compiled = compiled
    # A changed global or shape fails the entry's guards: a new entry.
    _STATE["scale"] = 3
    try:
        assert torch.equal(fn(x), x * 3)
        assert torch.equal(fn(torch.ones(2)), torch.full((2,), 3.0))
        assert len(fn._entries) == 3
        fn._compiled = _fail
        assert torch.equal(fn(x), x * 3)
    finally:
        _STATE["scale"] = 2
    fn._compiled = compiled
    assert torch.equal(fn(x), x * 2)


def test_guard_selected_method_and_closures_over_one_code():
    class Drafter(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def _forward(self, x):
            return x * self.scale

        forward = GuardSelectedCompiled(_forward, backend="eager")

    a, b = Drafter(2.0), Drafter(5.0)
    x = torch.ones(3)
    assert torch.equal(a(x), x * 2)
    assert torch.equal(b(x), x * 5)
    assert torch.equal(a(x), x * 2)
    assert torch.equal(Drafter.forward(b, x), x * 5)
    # torch._dynamo.disable runs the plain method, as for torch.compile.
    Drafter.forward._compiled = _fail
    assert torch.equal(torch._dynamo.disable(Drafter.forward)(b, x), x * 5)

    def make(scale):
        def closure(x):
            return x * scale

        return GuardSelectedCompiled(closure, backend="eager")

    two, three = make(2), make(3)
    assert torch.equal(two(x), x * 2)
    assert torch.equal(three(x), x * 3)
    two._compiled = three._compiled = _fail
    assert torch.equal(two(x), x * 2)
    assert torch.equal(three(x), x * 3)
